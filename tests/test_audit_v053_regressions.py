"""Comprehensive regression suite for every finding from the v0.5.1/v0.5.2 follow-up engineering audit.

Covers:
1. Delta-Softmax pre-spill LRUPromptCache copy isolation (`test_delta_lru_independence`)
2. Delta-Softmax strict per-query causal selection on RAM/Disk & default limits (`test_delta_causality`, `test_delta_default_causality`)
3. Delta-Softmax caller boolean/additive mask enforcement & unmappable rejection (`test_delta_explicit_mask`)
4. Delta-Softmax `<think>` draft erasure after overflow into cold L4 (`test_delta_gc_after_overflow`)
5. Delta-Softmax chronological birth-ID page ordering before Survival-Time RoPE (`test_delta_cold_age_order`)
6. Delta-Softmax pre-spill disk-tier preservation across save/load (`test_delta_disk_after_resume`)
7. Delta-Softmax mid-decode resume parity & working-set telemetry (`test_delta_mid_decode_resume`, `test_delta_working_set_telemetry`)
8. Full-coverage GQA 32L x 32G bounded FD pool & I/O poison guard (`test_gqa_l4_fd_pool_full_coverage_phi35_scale`, `test_gqa_io_error_poisons_session`)
9. PyTorch MLA save transparency at async refresh boundary (`test_save_transparent_at_refresh`)
10. Qwen4 reload preserves saved `async_prefetch` flag with explicit override (`test_qwen4_reload_keeps_sync_policy`)
11. Reader-aware superseded generation reclamation across all 5 savers (`test_repeated_saves_reclaim_unpinned_generations_all_5_savers`)
12. PyTorch MLA strict RAM budget includes staging tail between queries (`test_torch_ram_cap_includes_tail_between_queries`)
13. All 4 MLX session loaders reject unknown `format_version` / `version` (`test_mlx_loaders_reject_unknown_format_version`)
"""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path

import numpy as np
import pytest


def _dir_logical_bytes(root: Path) -> int:
    total = 0
    for p in root.rglob("*"):
        if p.is_file():
            total += p.stat().st_size
    return total


# ---------------------------------------------------------------------------
# Helpers for deterministic Delta-Softmax tests
# ---------------------------------------------------------------------------


def _make_identity_delta_attn(H_q: int = 2, H_kv: int = 1, D: int = 16, partial_rotary_factor: float = 0.25):
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxAttention
    from tests.test_delta_softmax_interop import MockDeltaSoftmaxQwen35Attention

    mx.random.seed(42)
    attn = MockDeltaSoftmaxQwen35Attention(
        hidden_size=D,
        num_attention_heads=H_q,
        num_key_value_heads=H_kv,
        head_dim=D,
        partial_rotary_factor=partial_rotary_factor,
    )
    eye = mx.eye(D, dtype=mx.float32)
    q_blocks = []
    for _ in range(H_q):
        q_blocks.append(eye)
        q_blocks.append(mx.zeros_like(eye))
    attn.q_proj.weight = mx.concatenate(q_blocks, axis=0)
    attn.k_proj.weight = mx.concatenate([eye] * H_kv, axis=0)
    attn.v_proj.weight = mx.concatenate([eye] * H_kv, axis=0)
    attn.o_proj.weight = mx.concatenate([eye / float(H_q)] * H_q, axis=1)
    attn.beta_multiplier = 0.0
    attn.erase_kernel.write_gate.weight = mx.zeros_like(attn.erase_kernel.write_gate.weight)
    mx.eval(attn.parameters())
    return attn, HorizonDeltaSoftmaxAttention(attn)


# ---------------------------------------------------------------------------
# 1. Delta-Softmax pre-spill copy isolation (Blocker 1)
# ---------------------------------------------------------------------------


def test_delta_lru_independence(tmp_path: Path) -> None:
    """Two copies of a short pre-spill disk-backed Delta-Softmax cache MUST never overwrite each other."""
    mx = pytest.importorskip("mlx.core")
    from mlx_lm.models.cache import LRUPromptCache
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxL4Cache

    H_q, H_kv, D = 2, 1, 16
    _, attn_hkv = _make_identity_delta_attn(H_q=H_q, H_kv=H_kv, D=D, partial_rotary_factor=0.0)

    c0 = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=1,
        sink_blocks=0,
        recent_blocks=0,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=tmp_path / "dsoft_lru",
        layer_idx=0,
        top_cold_pages=4,
    )
    lru = LRUPromptCache()
    c_a = c_b = None
    try:
        # 16-token prefix: 1 active page, 0 spilled pages (no L4 archives exist yet!)
        prefix_x = mx.zeros((1, 16, D), dtype=mx.float32)
        mx.eval(attn_hkv(prefix_x, cache=c0))
        assert c0.n_cold_pages == 0
        assert len(c0._l4_archives) == 0

        lru.insert_cache("m", [1, 2, 3], [c0])
        c_a = lru.fetch_nearest_cache("m", [1, 2, 3, 4])[0][0]
        c_b = lru.fetch_nearest_cache("m", [1, 2, 3, 5])[0][0]
        # Close parent to verify siblings stay fully independent
        c0.close()

        # Continuation A writes distinct vector [1, 0, ...] and triggers first spill
        va = np.zeros((1, 16, D), dtype=np.float32)
        va[0, :, 0] = 1.0
        mx.eval(attn_hkv(mx.array(va), cache=c_a))
        mx.eval(attn_hkv(mx.zeros((1, 16, D), dtype=mx.float32), cache=c_a))
        assert c_a.n_cold_pages >= 2 and c_a.disk_bytes() > 0

        q_a = np.zeros((1, 1, D), dtype=np.float32)
        q_a[0, 0, 0] = 5.0
        ck_a_before, cv_a_before, _ = c_a.retrieve_cold_for_query(
            mx.broadcast_to(mx.array(q_a).reshape(1, 1, 1, D), (1, H_q, 1, D)),
            top_pages=4,
        )
        mx.eval(cv_a_before)
        val_a_before = np.array(cv_a_before, dtype=np.float32).copy()

        # Continuation B writes distinct vector [0, 1, ...] and triggers its own first spill
        vb = np.zeros((1, 16, D), dtype=np.float32)
        vb[0, :, 1] = 1.0
        mx.eval(attn_hkv(mx.array(vb), cache=c_b))
        mx.eval(attn_hkv(mx.zeros((1, 16, D), dtype=mx.float32), cache=c_b))
        assert c_b.n_cold_pages >= 2 and c_b.disk_bytes() > 0

        # Re-reading continuation A MUST return the exact same data (untouched by B!)
        _, cv_a_after, _ = c_a.retrieve_cold_for_query(
            mx.broadcast_to(mx.array(q_a).reshape(1, 1, 1, D), (1, H_q, 1, D)),
            top_pages=4,
        )
        mx.eval(cv_a_after)
        val_a_after = np.array(cv_a_after, dtype=np.float32)
        np.testing.assert_allclose(val_a_after, val_a_before, atol=0.0, rtol=0.0)
        assert float(val_a_after[..., 0].max()) > 0.9
        assert float(np.abs(val_a_after[..., 1]).max()) < 1e-4

        # Closing B must not affect A
        c_b.close()
        _, cv_a_final, _ = c_a.retrieve_cold_for_query(
            mx.broadcast_to(mx.array(q_a).reshape(1, 1, 1, D), (1, H_q, 1, D)),
            top_pages=4,
        )
        mx.eval(cv_a_final)
        np.testing.assert_allclose(np.array(cv_a_final, dtype=np.float32), val_a_before, atol=0.0, rtol=0.0)
    finally:
        for c in (c0, c_a, c_b):
            if c is not None:
                c.close()


# ---------------------------------------------------------------------------
# 2. Delta-Softmax strict causality & explicit masks (Blocker 2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_disk", [False, True])
def test_delta_causality(tmp_path: Path, use_disk: bool) -> None:
    """Changing the second query token MUST NOT alter the first query token's output (0.000000 diff)."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxL4Cache

    H_q, H_kv, D = 2, 1, 16
    _, attn_hkv = _make_identity_delta_attn(H_q=H_q, H_kv=H_kv, D=D, partial_rotary_factor=0.25)

    def _build_cache(name: str) -> HorizonDeltaSoftmaxL4Cache:
        c = HorizonDeltaSoftmaxL4Cache(
            block_size=16,
            evict_eps=0.01,
            max_pages=1,
            sink_blocks=0,
            recent_blocks=0,
            n_kv_heads=H_kv,
            head_dim=D,
            nvme_dir=(tmp_path / name) if use_disk else None,
            layer_idx=0,
            top_cold_pages=1,
        )
        # Page 0 (strong key in dim 8), Page 1 (strong key in dim 10), Page 2 (active neutral)
        p0 = np.zeros((1, 16, D), dtype=np.float32); p0[0, :, 8] = 4.0
        p1 = np.zeros((1, 16, D), dtype=np.float32); p1[0, :, 10] = 4.0
        p2 = np.zeros((1, 16, D), dtype=np.float32); p2[0, :, 12] = 1.0
        mx.eval(attn_hkv(mx.array(p0), cache=c))
        mx.eval(attn_hkv(mx.array(p1), cache=c))
        mx.eval(attn_hkv(mx.array(p2), cache=c))
        assert c.n_cold_pages == 2
        return c

    c1 = _build_cache("c1")
    c2 = _build_cache("c2")
    try:
        q_a = np.zeros((1, 2, D), dtype=np.float32)
        q_a[0, 0, 8] = 3.0  # queries page 0
        q_a[0, 1, 8] = 3.0  # also queries page 0

        q_b = q_a.copy()
        q_b[0, 1, :] = 0.0
        q_b[0, 1, 10] = 12.0  # strongly favors page 1, competing for the 1 retrieval slot!

        y_a = attn_hkv(mx.array(q_a), cache=c1)
        y_b = attn_hkv(mx.array(q_b), cache=c2)
        mx.eval(y_a, y_b)
        diff0 = float(mx.max(mx.abs(y_a[:, 0, :] - y_b[:, 0, :])).item())
        assert diff0 == 0.0, f"Future query leaked into earlier Delta-Softmax output: diff={diff0}"
    finally:
        c1.close()
        c2.close()


def test_delta_default_causality(tmp_path: Path) -> None:
    """With default top_cold_pages=16 and 17 cold pages, changing query 1 must not change query 0."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxL4Cache

    H_q, H_kv, D = 2, 1, 32
    _, attn_hkv = _make_identity_delta_attn(H_q=H_q, H_kv=H_kv, D=D, partial_rotary_factor=0.25)

    c1 = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=2,
        sink_blocks=0,
        recent_blocks=0,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=tmp_path / "def_c1",
        layer_idx=0,
        top_cold_pages=16,
    )
    try:
        # Write 19 pages -> 17 cold pages, 2 active pages
        for p in range(19):
            arr = np.zeros((1, 16, D), dtype=np.float32)
            arr[0, :, 8 + (p % 24)] = 2.5 if p < 17 else 0.5
            mx.eval(attn_hkv(mx.array(arr), cache=c1))
        assert c1.n_cold_pages == 17
        c2 = copy.deepcopy(c1)
        try:
            q_a = np.zeros((1, 2, D), dtype=np.float32)
            q_a[0, 0, 8] = 4.0
            q_a[0, 1, 8] = 4.0
            q_b = q_a.copy()
            q_b[0, 1, :] = 0.0
            q_b[0, 1, 8 + 16] = 15.0  # strongly pulls page 16

            y_a = attn_hkv(mx.array(q_a), cache=c1)
            y_b = attn_hkv(mx.array(q_b), cache=c2)
            mx.eval(y_a, y_b)
            diff0 = float(mx.max(mx.abs(y_a[:, 0, :] - y_b[:, 0, :])).item())
            assert diff0 == 0.0, f"Default-limit causality leak: diff={diff0}"
        finally:
            c2.close()
    finally:
        c1.close()


def test_delta_explicit_mask() -> None:
    """Caller boolean & additive masks must be enforced even with 0 cold pages; unmappable masks raise."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxL4Cache

    H_q, H_kv, D = 2, 1, 16
    _, attn_hkv = _make_identity_delta_attn(H_q=H_q, H_kv=H_kv, D=D, partial_rotary_factor=0.0)

    rng = np.random.default_rng(7)
    x_a = rng.standard_normal((1, 8, D)).astype(np.float32)
    x_b = x_a.copy()
    x_b[0, 0, :] += 25.0  # huge change on blocked key 0

    # Boolean mask blocking key 0 for all queries >= 1
    m_bool = np.tril(np.ones((8, 8), dtype=np.bool_))
    m_bool[1:, 0] = False

    c1 = HorizonDeltaSoftmaxL4Cache(block_size=16, max_pages=4, n_kv_heads=H_kv, head_dim=D)
    c2 = HorizonDeltaSoftmaxL4Cache(block_size=16, max_pages=4, n_kv_heads=H_kv, head_dim=D)
    y1 = attn_hkv(mx.array(x_a), mask=mx.array(m_bool), cache=c1)
    y2 = attn_hkv(mx.array(x_b), mask=mx.array(m_bool), cache=c2)
    mx.eval(y1, y2)
    diff_last = float(mx.max(mx.abs(y1[:, -1, :] - y2[:, -1, :])).item())
    assert diff_last == 0.0, f"Boolean mask ignored on Delta-Softmax: diff={diff_last}"

    # Additive mask blocking key 0
    m_add = np.where(m_bool, 0.0, -1e9).astype(np.float32)
    c3 = HorizonDeltaSoftmaxL4Cache(block_size=16, max_pages=4, n_kv_heads=H_kv, head_dim=D)
    c4 = HorizonDeltaSoftmaxL4Cache(block_size=16, max_pages=4, n_kv_heads=H_kv, head_dim=D)
    y3 = attn_hkv(mx.array(x_a), mask=mx.array(m_add), cache=c3)
    y4 = attn_hkv(mx.array(x_b), mask=mx.array(m_add), cache=c4)
    mx.eval(y3, y4)
    assert float(mx.max(mx.abs(y3[:, -1, :] - y4[:, -1, :])).item()) == 0.0

    # Fully masked row must produce exact 0 (not uniform mean!)
    m_zero = np.zeros((8, 8), dtype=np.bool_)
    c5 = HorizonDeltaSoftmaxL4Cache(block_size=16, max_pages=4, n_kv_heads=H_kv, head_dim=D)
    y5 = attn_hkv(mx.array(x_a), mask=mx.array(m_zero), cache=c5)
    mx.eval(y5)
    assert float(mx.max(mx.abs(y5)).item()) == 0.0

    # Unmappable mask shape must raise ValueError explicitly
    c6 = HorizonDeltaSoftmaxL4Cache(block_size=16, max_pages=4, n_kv_heads=H_kv, head_dim=D)
    with pytest.raises(ValueError):
        attn_hkv(mx.array(x_a), mask=mx.ones((8, 3), dtype=mx.bool_), cache=c6)


# ---------------------------------------------------------------------------
# 3. Delta-Softmax draft erasure after overflow & chronological RoPE order
# ---------------------------------------------------------------------------


def test_delta_gc_after_overflow(tmp_path: Path) -> None:
    """A 6-page `<think>` draft overflowing `max_pages=4` MUST still be completely erased on `</think>`."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxL4Cache

    H_q, H_kv, D = 2, 1, 16
    attn, attn_hkv = _make_identity_delta_attn(H_q=H_q, H_kv=H_kv, D=D, partial_rotary_factor=0.0)
    # Enable strong erasure on think_end_mask
    attn.beta_multiplier = 1.0
    attn.erase_kernel.write_gate.weight = mx.zeros_like(attn.erase_kernel.write_gate.weight)
    mx.eval(attn.parameters())

    c = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=4,
        sink_blocks=1,
        recent_blocks=1,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=tmp_path / "gc_ovf",
        layer_idx=0,
        top_cold_pages=8,
    )
    try:
        # 1 sink page (outside think)
        x_sink = mx.zeros((1, 16, D), dtype=mx.float32)
        attn_hkv._cur_in_think_mask = mx.zeros((1, 16), dtype=mx.bool_)
        attn_hkv._cur_think_end_mask = mx.zeros((1, 16), dtype=mx.bool_)
        mx.eval(attn_hkv(x_sink, cache=c))

        # 6 draft pages inside <think> -> overflows max_pages=4, spilling 3 draft pages (48 tokens) to cold L4!
        draft_vec = np.zeros((1, 16, D), dtype=np.float32)
        draft_vec[0, :, 4] = 3.0
        attn_hkv._cur_in_think_mask = mx.ones((1, 16), dtype=mx.bool_)
        attn_hkv._cur_think_end_mask = mx.zeros((1, 16), dtype=mx.bool_)
        for _ in range(6):
            mx.eval(attn_hkv(mx.array(draft_vec), cache=c))
        assert c.n_cold_pages == 3, f"Expected 3 spilled draft pages, got {c.n_cold_pages}"

        # Closing </think> event fires erasure pulse -> MUST erase BOTH active AND spilled cold draft pages!
        close_x = np.zeros((1, 16, D), dtype=np.float32)
        close_x[0, 0, :] = draft_vec[0, 0, :]  # aligned erasure cue at token 0
        te = np.zeros((1, 16), dtype=np.bool_)
        te[0, 0] = True
        attn_hkv._cur_in_think_mask = mx.zeros((1, 16), dtype=mx.bool_)
        attn_hkv._cur_think_end_mask = mx.array(te)
        mx.eval(attn_hkv(mx.array(close_x), cache=c))

        assert c.n_cold_pages == 0, f"Spilled draft pages survived erasure: n_cold_pages={c.n_cold_pages}"
        # Retrieving cold pages MUST return 0 tokens!
        ck, cv, clm = c.retrieve_cold_for_query(mx.ones((1, H_q, 1, D), dtype=mx.float32), top_pages=8)
        mx.eval(ck, cv, clm)
        assert int(ck.shape[2]) == 0
    finally:
        c.close()


def test_delta_cold_age_order() -> None:
    """Evicting middle page 1 while keeping active pages [0, 2] MUST yield chronological order [0, 1, 2]."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxL4Cache

    H_q, H_kv, D, blk = 2, 1, 16, 4
    c = HorizonDeltaSoftmaxL4Cache(
        block_size=blk,
        evict_eps=0.01,
        max_pages=2,
        sink_blocks=1,
        recent_blocks=1,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=None,
        top_cold_pages=4,
    )
    # Commit pages 0, 1, 2 with distinct sentinel values in channel 0: 10.0, 20.0, 30.0
    for pid, val in ((0, 10.0), (1, 20.0), (2, 30.0)):
        k_sub = mx.full((1, H_kv, blk, D), float(val), dtype=mx.float32)
        v_sub = mx.full((1, H_kv, blk, D), float(val), dtype=mx.float32)
        u_sub = mx.zeros((1, H_kv, blk, 4), dtype=mx.float32)
        w_sub = mx.ones((1, H_kv, blk, 4), dtype=mx.float32)
        b_sub = mx.zeros((1, H_kv, blk), dtype=mx.float32)
        g_sub = mx.ones((1, H_kv, blk), dtype=mx.float32)
        kappa = mx.zeros((H_kv,), dtype=mx.float32)
        _, _, _, lm_end, _ = c.prepare_subblock(k_sub, v_sub, u_sub, b_sub, kappa)
        c.commit_subblock(k_sub, v_sub, w_sub, g_sub, lm_end)

    # Confirm middle page 1 spilled while active pages are [0, 2]
    assert c._active_page_ids == [0, 2]
    assert c.n_cold_pages == 1

    # Query step: merged K/V MUST be ordered [page 0 (10), page 1 (20), page 2 (30), cur (40)]!
    q_sub = mx.ones((1, H_q, 1, D), dtype=mx.float32)
    k_cur = mx.full((1, H_kv, 1, D), 40.0, dtype=mx.float32)
    v_cur = mx.full((1, H_kv, 1, D), 40.0, dtype=mx.float32)
    u_cur = mx.zeros((1, H_kv, 1, 4), dtype=mx.float32)
    b_cur = mx.zeros((1, H_kv, 1), dtype=mx.float32)
    kappa = mx.zeros((H_kv,), dtype=mx.float32)
    k_all, v_all, _, _, surv_q_off = c.prepare_subblock(
        k_cur, v_cur, u_cur, b_cur, kappa, q_sub=q_sub
    )
    mx.eval(k_all, v_all)
    # Sample first token of each page + current token in channel 0
    page_vals = [float(v_all[0, 0, idx, 0].item()) for idx in (0, blk, 2 * blk, 3 * blk)]
    assert surv_q_off == 3 * blk
    assert abs(page_vals[0] - 10.0) < 0.2 and abs(page_vals[1] - 20.0) < 0.2 and abs(page_vals[2] - 30.0) < 0.2 and abs(page_vals[3] - 40.0) < 0.2, (
        f"Expected chronological [10, 20, 30, 40], got {page_vals}"
    )


# ---------------------------------------------------------------------------
# 4. Delta-Softmax pre-spill resume tier & mid-decode resume + telemetry
# ---------------------------------------------------------------------------


def test_delta_disk_after_resume(tmp_path: Path) -> None:
    """Resuming a disk-configured Delta-Softmax session saved BEFORE its first spill MUST stay disk-backed."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import (
        HorizonDeltaSoftmaxL4Cache,
        load_delta_softmax_session,
        save_delta_softmax_session,
    )

    H_q, H_kv, D = 2, 1, 16
    _, attn_hkv = _make_identity_delta_attn(H_q=H_q, H_kv=H_kv, D=D, partial_rotary_factor=0.0)

    c = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=3,
        sink_blocks=1,
        recent_blocks=1,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=tmp_path / "live_pre_spill",
        layer_idx=0,
    )
    loaded = None
    try:
        # 3 active pages -> 0 spills yet!
        for _ in range(3):
            mx.eval(attn_hkv(mx.ones((1, 16, D), dtype=mx.float32), cache=c))
        assert c.n_cold_pages == 0 and c.disk_bytes() == 0

        sdir = tmp_path / "saved_pre_spill"
        save_delta_softmax_session([c], sdir)
        c.close()

        loaded = load_delta_softmax_session(sdir)
        cl: HorizonDeltaSoftmaxL4Cache = loaded[0]
        # Append 5 more pages -> MUST spill to disk, NOT RAM!
        for _ in range(5):
            mx.eval(attn_hkv(mx.ones((1, 16, D), dtype=mx.float32), cache=cl))
        assert cl.n_cold_pages == 5
        assert cl.disk_bytes() > 0, "Resumed pre-spill disk-backed session silently switched to RAM!"
        assert all(a.is_disk for a in cl._l4_archives)
    finally:
        c.close()
        if loaded is not None:
            for x in loaded:
                if hasattr(x, "close"):
                    x.close()


def test_delta_mid_decode_resume_and_working_set_telemetry(tmp_path: Path) -> None:
    """Mid-decode save/reload at refresh_interval=16 MUST match live output exactly AND report working_set_bytes."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import (
        HorizonDeltaSoftmaxL4Cache,
        load_delta_softmax_session,
        save_delta_softmax_session,
    )

    H_q, H_kv, D = 2, 1, 16
    _, attn_hkv = _make_identity_delta_attn(H_q=H_q, H_kv=H_kv, D=D, partial_rotary_factor=0.25)

    c = HorizonDeltaSoftmaxL4Cache(
        block_size=16,
        evict_eps=0.01,
        max_pages=2,
        sink_blocks=0,
        recent_blocks=0,
        n_kv_heads=H_kv,
        head_dim=D,
        nvme_dir=tmp_path / "mid_dec",
        layer_idx=0,
        top_cold_pages=1,
        refresh_interval=16,
    )
    loaded = None
    try:
        # 5 pages with distinct features -> 3 cold pages, 2 active
        for p in range(5):
            arr = np.zeros((1, 16, D), dtype=np.float32)
            arr[0, :, 4 + p] = 5.0
            mx.eval(attn_hkv(mx.array(arr), cache=c))
        assert c.n_cold_pages == 3
        assert c.working_set_bytes() == 0

        # Single-token query 1 warms _cold_dec_cache
        q1 = np.zeros((1, 1, D), dtype=np.float32)
        q1[0, 0, 4] = 6.0
        mx.eval(attn_hkv(mx.array(q1), cache=c))
        assert c._cold_dec_cache is not None
        expected_ws = sum(int(a.nbytes) for a in c._cold_dec_cache[:3])
        assert c.working_set_bytes() == expected_ws and expected_ws > 0

        # Save mid-decode & reload
        sdir = tmp_path / "mid_dec_sess"
        save_delta_softmax_session([c], sdir)
        loaded = load_delta_softmax_session(sdir)
        cl: HorizonDeltaSoftmaxL4Cache = loaded[0]
        assert cl.working_set_bytes() == expected_ws

        # Query 2 (different direction!) MUST reuse cached decode selection identically on both live and reloaded!
        q2 = np.zeros((1, 1, D), dtype=np.float32)
        q2[0, 0, 5] = 8.0
        y_live = attn_hkv(mx.array(q2), cache=c)
        y_reloaded = attn_hkv(mx.array(q2), cache=cl)
        mx.eval(y_live, y_reloaded)
        diff = float(mx.max(mx.abs(y_live - y_reloaded)).item())
        assert diff == 0.0, f"Mid-decode resume diverged: max_diff={diff}"
    finally:
        c.close()
        if loaded is not None:
            for x in loaded:
                if hasattr(x, "close"):
                    x.close()


# ---------------------------------------------------------------------------
# 5. Full-coverage GQA 32L x 32G bounded FD pool & I/O poison guard (Blocker 3)
# ---------------------------------------------------------------------------


def test_gqa_l4_fd_pool_full_coverage_phi35_scale(tmp_path: Path) -> None:
    """Phi-3.5 scale (32 layers x 32 KV groups = 1,024 archives = 2,048-6,144 logical files)
    stays within bounded OS FD pool across simultaneous open, save, reload, and private delta writes!"""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.gqa_cache import HorizonGQACache, load_gqa_session, save_gqa_session
    from palimpsest.mlx_x0.l4_archive import _L4_FD_POOL

    n_layers, n_kv, d_h = 32, 32, 8
    caches_a: list[HorizonGQACache] = []
    caches_b: list[HorizonGQACache] | None = None
    try:
        # 1. Create 32L x 32G = 1,024 disk archives (2,048 logical files)
        for li in range(n_layers):
            c = HorizonGQACache(
                n_q=n_kv,
                n_kv=n_kv,
                head_dim=d_h,
                layer_idx=li,
                hot_window=16,
                sink=4,
                k_ep=[0] * n_kv,
                l4_mask=[True] * n_kv,
                disk_dir=tmp_path / "phi_live",
                box_block_size=16,
            )
            # Evict 1 full block directly into group 0 & group 31 of each layer to verify I/O
            st = c.layer_state
            k_i8 = np.ones((16, d_h), dtype=np.int8)
            v_i8 = np.full((16, d_h), li + 1, dtype=np.int8)
            ks = np.ones((16,), dtype=np.float16)
            vs = np.ones((16,), dtype=np.float16)
            pos = np.arange(4, 20, dtype=np.int32)
            for g in (0, n_kv - 1):
                st.l4_archives[g].append_evicted(k_i8, v_i8, ks, vs, pos)
            st.t = 36
            caches_a.append(c)

        assert _L4_FD_POOL.open_count() <= _L4_FD_POOL.max_open

        # 2. Save while live & open SECOND copy simultaneously (4,096 logical files!)
        sdir = tmp_path / "phi_saved"
        save_gqa_session(caches_a, sdir)
        caches_b = load_gqa_session(sdir)
        assert _L4_FD_POOL.open_count() <= _L4_FD_POOL.max_open

        # 3. Append new evicted blocks to reloaded session (triggers private delta files -> 6,144 logical files!)
        pos2 = np.arange(20, 36, dtype=np.int32)
        k2 = np.ones((16, d_h), dtype=np.int8)
        v2 = np.full((16, d_h), 77, dtype=np.int8)
        ks2 = np.ones((16,), dtype=np.float16)
        vs2 = np.ones((16,), dtype=np.float16)
        for c_re in caches_b:
            for g in range(n_kv):
                c_re.layer_state.l4_archives[g].append_evicted(k2, v2, ks2, vs2, pos2)
        assert _L4_FD_POOL.open_count() <= _L4_FD_POOL.max_open

        # 4. Verify data integrity on both base block and delta block
        blk0 = caches_b[5].layer_state.l4_archives[0]._read_blocks_disk(np.array([0, 1], dtype=np.int32))
        assert int(blk0[0]["v"][0, 0]) == 6
        assert int(blk0[1]["v"][0, 0]) == 77
    finally:
        for c in caches_a:
            c.close()
        if caches_b is not None:
            for c in caches_b:
                c.close()


def test_gqa_io_error_poisons_session(tmp_path: Path) -> None:
    """An OSError during a GQA layer forward poisons the shared session health so skewed offsets are blocked."""
    mx = pytest.importorskip("mlx.core")
    import mlx.nn as nn
    from horizonkv.gqa_cache import HorizonGQAAttention, HorizonGQACache, save_gqa_session

    class _TinyAttn(nn.Module):
        def __init__(self, d: int = 16):
            super().__init__()
            self.n_heads = 2
            self.n_kv_heads = 2
            self.head_dim = d // 2
            self.scale = (d // 2) ** -0.5
            self.q_proj = nn.Linear(d, d, bias=False)
            self.k_proj = nn.Linear(d, d, bias=False)
            self.v_proj = nn.Linear(d, d, bias=False)
            self.o_proj = nn.Linear(d, d, bias=False)

    a0 = HorizonGQAAttention(_TinyAttn())
    a1 = HorizonGQAAttention(_TinyAttn())
    shared_health: list[str | None] = [None]
    c0 = HorizonGQACache(n_q=2, n_kv=2, head_dim=8, layer_idx=0, hot_window=8, k_ep=[0, 0], l4_mask=[False, False])
    c1 = HorizonGQACache(n_q=2, n_kv=2, head_dim=8, layer_idx=1, hot_window=8, k_ep=[0, 0], l4_mask=[False, False])
    c0._session_health = shared_health
    c1._session_health = shared_health

    def _boom(*args, **kwargs):
        raise OSError(24, "Too many open files")

    c1.layer_state.forward_chunk = _boom  # type: ignore[method-assign]
    x = mx.zeros((1, 4, 16), dtype=mx.float32)
    mx.eval(a0(x, cache=c0))
    with pytest.raises(OSError):
        a1(x, cache=c1)

    # Layer 0 is now poisoned too and refuses silent further use or saving
    with pytest.raises(RuntimeError, match="unusable"):
        a0(x, cache=c0)
    with pytest.raises(RuntimeError, match="poisoned"):
        save_gqa_session([c0, c1], tmp_path / "poisoned_save")


# ---------------------------------------------------------------------------
# 6. PyTorch MLA save transparency at refresh boundary & strict tail RAM cap
# ---------------------------------------------------------------------------


def test_save_transparent_at_refresh(tmp_path: Path) -> None:
    """Calling `save_session()` at an async prefetch refresh boundary MUST NOT change the continuing live handle."""
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from horizonkv.torch_mla import TorchHorizonMLACache

    torch.manual_seed(2026)
    d_c, d_pe, H, B = 64, 16, 4, 16
    sink, hot_window = 4, 8
    T = 128

    c_data = torch.randn((T, d_c), dtype=torch.float32) * 0.1
    pe_data = torch.randn((T, d_pe), dtype=torch.float32) * 0.1
    k10_c = F.normalize(torch.randn((d_c,)), dim=-1) * 16.0
    k50_c = F.normalize(torch.randn((d_c,)), dim=-1) * 16.0
    c_data[10] = k10_c
    c_data[50] = k50_c

    q10_abs = torch.zeros((H, 1, d_c), dtype=torch.float32); q10_abs[:, 0] = k10_c
    q50_abs = torch.zeros((H, 1, d_c), dtype=torch.float32); q50_abs[:, 0] = k50_c
    q_pe = torch.zeros((H, 1, d_pe), dtype=torch.float32)
    z_c = torch.zeros((1, d_c), dtype=torch.float32)
    z_pe = torch.zeros((1, d_pe), dtype=torch.float32)

    def _run_arm(do_save: bool):
        c = TorchHorizonMLACache(
            kv_lora_rank=d_c,
            qk_rope_head_dim=d_pe,
            sink=sink,
            hot_window=hot_window,
            device="cpu",
            dtype=torch.float32,
            disk_path=tmp_path / f"arm_{do_save}",
            box_block_size=B,
            box_top_blocks=1,
            k_per_query=1,
            top_tokens=1,
            expand_lo=0,
            expand_hi=0,
            max_l4_tokens=1,
            refresh_interval=2,
            async_prefetch=True,
        )
        try:
            c.update(c_data, pe_data)
            # Step 0 warm (_dec_age=1), Step 1 triggers 1-step-ahead prefetch for q10 (_dec_age=2)
            c.fetch_active_latents(q10_abs, q_pe, z_c, z_pe, return_positions=True)
            c.fetch_active_latents(q10_abs, q_pe, z_c, z_pe, return_positions=True)
            assert c._pending_prefetch is not None
            if do_save:
                c.save_session(tmp_path / "saved_mid_prefetch")
                assert c._pending_prefetch is None
            # Step 2 queries with q50; async prefetch from Step 1 MUST deliver identical selection regardless of save!
            kc, kpe, kpos = c.fetch_active_latents(q50_abs, q_pe, z_c, z_pe, return_positions=True)
            return kc.clone(), kpe.clone(), kpos.clone()
        finally:
            c.close()

    kc_nosave, _, pos_nosave = _run_arm(do_save=False)
    kc_save, _, pos_save = _run_arm(do_save=True)
    assert torch.equal(pos_nosave, pos_save), f"Positions differed after save: {pos_nosave} vs {pos_save}"
    assert torch.equal(kc_nosave, kc_save), "Latents differed after save at refresh boundary!"


def test_torch_ram_cap_includes_tail_between_queries(tmp_path: Path) -> None:
    """Appending tail tokens past a tight RAM budget MUST release the resident index immediately (between queries)."""
    torch = pytest.importorskip("torch")
    from horizonkv.torch_mla import TorchHorizonMLACache

    torch.manual_seed(77)
    d_c, d_pe, H, B = 16, 8, 2, 16
    c = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=0,
        hot_window=0,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "tight_cap",
        box_block_size=B,
        sbox_size=8,
        tier_policy="auto",
        box_index_mode="auto",
        host_ram_budget_mib=1.0,  # overwritten to exact tight byte budget below
    )
    try:
        # 128 blocks = 16 super-boxes; warm the resident index cleanly
        n_tok = 128 * B
        c.update(torch.randn((n_tok, d_c)), torch.randn((n_tok, d_pe)))
        # Measure exact resident index size when warmed under generous budget
        q_abs = torch.randn((H, 1, d_c))
        q_pe = torch.randn((H, 1, d_pe))
        c.fetch_active_latents(q_abs, q_pe)
        idx_bytes = c.resident_index_bytes()
        assert idx_bytes > 0

        # Tighten budget to idx_bytes + 1, then append 15 tail tokens (exceeding budget if index stays resident!)
        c._ram_budget_bytes = idx_bytes + 1
        c.update(torch.randn((15, d_c)), torch.randn((15, d_pe)))
        assert c.host_bytes() <= c._ram_budget_bytes, (
            f"Retained host_bytes={c.host_bytes()} exceeded tight budget={c._ram_budget_bytes} between queries!"
        )
        assert c.ram_archive_capacity_bytes() <= c._ram_budget_bytes
    finally:
        c.close()


# ---------------------------------------------------------------------------
# 7. Qwen4 reload preserves sync async_prefetch policy
# ---------------------------------------------------------------------------


def test_qwen4_reload_keeps_sync_policy(tmp_path: Path) -> None:
    """Saving Qwen4 with async_prefetch=False MUST reload with async_prefetch=False by default, with override."""
    mx = pytest.importorskip("mlx.core")
    import horizonkv
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, close_qwen4_cache

    c = HorizonQwen4LayerCache(
        n_kv_heads=2,
        head_dim=32,
        idx_dim=16,
        compress_ratio=4,
        disk_path=tmp_path / "q4_live" / "L00",
        hot_window=16,
        refresh_interval=8,
        async_prefetch=False,
    )
    reloaded_def = reloaded_ovr = None
    try:
        k = mx.zeros((1, 2, 16, 32), dtype=mx.bfloat16)
        v = mx.zeros((1, 2, 16, 32), dtype=mx.bfloat16)
        bk = mx.zeros((1, 4, 16), dtype=mx.float16)
        c.append_blocks(k, v, bk)
        c.update_hot(k, v, 16)
        c.offset = 16

        sdir = tmp_path / "q4_sync_sess"
        horizonkv.save_session([c], sdir)

        reloaded_def = horizonkv.load_session(sdir)
        assert reloaded_def[0].async_prefetch is False, "load_session silently flipped async_prefetch=False to True!"

        reloaded_ovr = horizonkv.load_session(sdir, async_prefetch=True)
        assert reloaded_ovr[0].async_prefetch is True, "Explicit async_prefetch=True override did not apply!"
    finally:
        c.close()
        if reloaded_def is not None:
            close_qwen4_cache(reloaded_def)
        if reloaded_ovr is not None:
            close_qwen4_cache(reloaded_ovr)


# ---------------------------------------------------------------------------
# 8. Superseded generation reclamation across all 5 savers & reader safety
# ---------------------------------------------------------------------------


def test_repeated_saves_reclaim_unpinned_generations_all_5_savers(tmp_path: Path) -> None:
    """5 repeated saves to the same dir with no live readers MUST NOT grow to 4.5-5x disk usage,
    while pinned live readers MUST keep their generation intact until closed."""
    mx = pytest.importorskip("mlx.core")
    torch = pytest.importorskip("torch")
    from horizonkv.delta_softmax import (
        HorizonDeltaSoftmaxL4Cache,
        load_delta_softmax_session,
        save_delta_softmax_session,
    )
    from horizonkv.gqa_cache import HorizonGQACache, load_gqa_session, save_gqa_session
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session
    from horizonkv.torch_mla import TorchHorizonMLACache
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        save_qwen4_session,
    )

    # 1. GQA
    c_gqa = HorizonGQACache(
        n_q=2, n_kv=2, head_dim=16, layer_idx=0, hot_window=8, sink=4,
        k_ep=[0, 0], l4_mask=[True, True], disk_dir=tmp_path / "live_gqa", box_block_size=16,
    )
    try:
        for g in range(2):
            c_gqa.layer_state.l4_archives[g].append_evicted(
                np.ones((64, 16), dtype=np.int8), np.ones((64, 16), dtype=np.int8),
                np.ones((64,), dtype=np.float16), np.ones((64,), dtype=np.float16),
                np.arange(4, 68, dtype=np.int32),
            )
        c_gqa.layer_state.t = 76
        d_gqa = tmp_path / "sess_gqa"
        save_gqa_session([c_gqa], d_gqa)
        sz1 = _dir_logical_bytes(d_gqa)
        for _ in range(4):
            save_gqa_session([c_gqa], d_gqa)
        sz5 = _dir_logical_bytes(d_gqa)
        assert sz5 <= int(sz1 * 1.5), f"GQA repeated saves grew without reclamation: {sz1} -> {sz5}"
        # Verify live reader pins its generation across replacements
        reader_gqa = load_gqa_session(d_gqa)
        try:
            save_gqa_session([c_gqa], d_gqa)
            save_gqa_session([c_gqa], d_gqa)
            blk = reader_gqa[0].layer_state.l4_archives[0]._read_blocks_disk(np.array([0], dtype=np.int32))
            assert int(blk[0]["v"][0, 0]) == 1
        finally:
            reader_gqa[0].close()
    finally:
        c_gqa.close()

    # 2. MLX MLA
    c_mla = HorizonMLACache(
        kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=8,
        disk_path=tmp_path / "live_mla" / "L00", box_block_size=16,
    )
    try:
        c_mla.update(mx.ones((1, 80, 32), dtype=mx.float32), mx.ones((1, 80, 16), dtype=mx.float32))
        d_mla = tmp_path / "sess_mla"
        save_mla_session([c_mla], d_mla)
        sz1 = _dir_logical_bytes(d_mla)
        for _ in range(4):
            save_mla_session([c_mla], d_mla)
        sz5 = _dir_logical_bytes(d_mla)
        assert sz5 <= int(sz1 * 1.5), f"MLX MLA repeated saves grew: {sz1} -> {sz5}"
        # Reopen works cleanly
        r_mla = load_mla_session(d_mla)
        r_mla[0].close()
    finally:
        c_mla.close()

    # 3. Delta-Softmax
    _, attn_hkv = _make_identity_delta_attn(H_q=2, H_kv=1, D=16, partial_rotary_factor=0.0)
    c_ds = HorizonDeltaSoftmaxL4Cache(
        block_size=16, max_pages=1, sink_blocks=0, recent_blocks=0,
        n_kv_heads=1, head_dim=16, nvme_dir=tmp_path / "live_ds", layer_idx=0,
    )
    try:
        for _ in range(4):
            mx.eval(attn_hkv(mx.ones((1, 16, 16), dtype=mx.float32), cache=c_ds))
        d_ds = tmp_path / "sess_ds"
        save_delta_softmax_session([c_ds], d_ds)
        sz1 = _dir_logical_bytes(d_ds)
        for _ in range(4):
            save_delta_softmax_session([c_ds], d_ds)
        sz5 = _dir_logical_bytes(d_ds)
        assert sz5 <= int(sz1 * 1.5), f"Delta-Softmax repeated saves grew: {sz1} -> {sz5}"
        r_ds = load_delta_softmax_session(d_ds)
        r_ds[0].close()
    finally:
        c_ds.close()

    # 4. Torch MLA
    c_tmla = TorchHorizonMLACache(
        kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=8,
        device="cpu", dtype=torch.float32, disk_path=tmp_path / "live_tmla" / "L00", box_block_size=16,
    )
    try:
        c_tmla.update(torch.ones((80, 32)), torch.ones((80, 16)))
        d_tmla = tmp_path / "sess_tmla"
        c_tmla.save_session(d_tmla)
        sz1 = _dir_logical_bytes(d_tmla)
        for _ in range(4):
            c_tmla.save_session(d_tmla)
        sz5 = _dir_logical_bytes(d_tmla)
        assert sz5 <= int(sz1 * 1.5), f"Torch MLA repeated saves grew: {sz1} -> {sz5}"
        r_tmla = TorchHorizonMLACache.load_session(d_tmla)
        r_tmla.close()
    finally:
        c_tmla.close()

    # 5. Qwen4
    c_q4 = HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=32, idx_dim=16, compress_ratio=4,
        disk_path=tmp_path / "live_q4" / "L00", hot_window=16,
    )
    try:
        k = mx.ones((1, 2, 64, 32), dtype=mx.bfloat16)
        v = mx.ones((1, 2, 64, 32), dtype=mx.bfloat16)
        bk = mx.ones((1, 16, 16), dtype=mx.float16)
        c_q4.append_blocks(k, v, bk)
        c_q4.update_hot(k[:, :, -16:, :], v[:, :, -16:, :], 64)
        c_q4.offset = 64
        d_q4 = tmp_path / "sess_q4"
        save_qwen4_session([c_q4], d_q4)
        sz1 = _dir_logical_bytes(d_q4)
        for _ in range(4):
            save_qwen4_session([c_q4], d_q4)
        sz5 = _dir_logical_bytes(d_q4)
        assert sz5 <= int(sz1 * 1.5), f"Qwen4 repeated saves grew: {sz1} -> {sz5}"
        r_q4 = load_qwen4_session(d_q4)
        close_qwen4_cache(r_q4)
    finally:
        c_q4.close()


# ---------------------------------------------------------------------------
# 9. All 4 MLX loaders reject unknown format_version / version (999, True, missing)
# ---------------------------------------------------------------------------


def test_mlx_loaders_reject_unknown_format_version(tmp_path: Path) -> None:
    """GQA, MLX MLA, Qwen4, and Delta-Softmax loaders MUST refuse version 999 / bool / missing before loading."""
    mx = pytest.importorskip("mlx.core")
    from horizonkv.delta_softmax import (
        HorizonDeltaSoftmaxL4Cache,
        load_delta_softmax_session,
        save_delta_softmax_session,
    )
    from horizonkv.gqa_cache import HorizonGQACache, load_gqa_session, save_gqa_session
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, load_qwen4_session, save_qwen4_session

    def _check_rejects(sdir: Path, loader, ver_key: str) -> None:
        meta_path = sdir / "meta.json"
        orig = json.loads(meta_path.read_text(encoding="utf-8"))
        for bad in (999, 0, True, "999", None):
            tampered = dict(orig)
            if bad is None:
                tampered.pop(ver_key, None)
            else:
                tampered[ver_key] = bad
            meta_path.write_text(json.dumps(tampered), encoding="utf-8")
            with pytest.raises(ValueError, match="version"):
                loader(sdir)
        # Also reject unknown `format_version` even on loaders whose primary key is `version`
        if ver_key != "format_version":
            tampered = dict(orig)
            tampered["format_version"] = 999
            meta_path.write_text(json.dumps(tampered), encoding="utf-8")
            with pytest.raises(ValueError, match="format_version"):
                loader(sdir)
        meta_path.write_text(json.dumps(orig), encoding="utf-8")

    # GQA
    c_gqa = HorizonGQACache(n_q=2, n_kv=2, head_dim=8, layer_idx=0, hot_window=8, k_ep=[0, 0], l4_mask=[False, False])
    try:
        d_gqa = tmp_path / "v_gqa"
        save_gqa_session([c_gqa], d_gqa)
        _check_rejects(d_gqa, load_gqa_session, "format_version")
    finally:
        c_gqa.close()

    # MLX MLA
    c_mla = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=2, hot_window=4, disk_path=tmp_path / "l_mla" / "L00", box_block_size=8)
    try:
        c_mla.update(mx.ones((1, 16, 16), dtype=mx.float32), mx.ones((1, 16, 8), dtype=mx.float32))
        d_mla = tmp_path / "v_mla"
        save_mla_session([c_mla], d_mla)
        _check_rejects(d_mla, load_mla_session, "version")
    finally:
        c_mla.close()

    # Qwen4
    c_q4 = HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, disk_path=tmp_path / "l_q4" / "L00", hot_window=8)
    try:
        k = mx.ones((1, 2, 16, 16), dtype=mx.bfloat16)
        v = mx.ones((1, 2, 16, 16), dtype=mx.bfloat16)
        bk = mx.ones((1, 4, 8), dtype=mx.float16)
        c_q4.append_blocks(k, v, bk)
        c_q4.update_hot(k[:, :, -8:, :], v[:, :, -8:, :], 16)
        c_q4.offset = 16
        d_q4 = tmp_path / "v_q4"
        save_qwen4_session([c_q4], d_q4)
        _check_rejects(d_q4, load_qwen4_session, "version")
    finally:
        c_q4.close()

    # Delta-Softmax
    c_ds = HorizonDeltaSoftmaxL4Cache(block_size=8, max_pages=2, n_kv_heads=1, head_dim=8, layer_idx=0)
    try:
        d_ds = tmp_path / "v_ds"
        save_delta_softmax_session([c_ds], d_ds)
        _check_rejects(d_ds, load_delta_softmax_session, "format_version")
    finally:
        c_ds.close()
