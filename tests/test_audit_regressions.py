"""Regression test suite covering every finding from the HorizonKV 0.3.0 engineering audit.

Covers:
  1. Atomic generation-isolated checkpoint replacements (MLX MLA, Qwen4, PyTorch MLA)
  2. Open-reader re-export from pinned FDs after source directory replacement (MLX MLA, Qwen4, PyTorch MLA)
  3. Live writer freeze on in-place save preventing rollback/append corruption (MLX MLA, Qwen4)
  4. Skewed layer-offset rejection & HF dimension-mismatch rejection before model mutation
  5. RAM-tier LRUPromptCache deepcopy() across GQA, MLA, Qwen4, and Qwen4 snapshot with overlay
  6. Custom attention mask enforcement (boolean, additive, all-masked zero row, integer mask)
  7. PyTorch multi-token update invalidating stale decode selection
  8. MLX MLA batch>1 rejection & vLLM incomplete layer-map rejection
  9. Resumed Qwen4 session O(1) Host RAM via per-reader temp NVMe delta files (plaintext + encrypted)
 10. PyTorch first-prefill query tiling (zero quadratic O(H*L^2) score tensor)
 11. Public Qwen4 alias auto-registration on `import horizonkv`
 12. GQA detection rejecting Qwen3.5-style gated query projections
 13. CLI chat token-ID tracking (no logprobs retention) & honest `hkv info` vLLM status
 14. 64K coding eval anchor validation & field-bound swapped-answer rejection
 15. Receipt verifier recomputing probe hits from per-probe evidence
"""

from __future__ import annotations

import copy
import json
import shutil
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest

pytest.importorskip("mlx", reason="Apple Silicon MLX backend not available on this platform")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402

try:
    import torch

    _HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore[assignment]
    _HAS_TORCH = False

_needs_torch = pytest.mark.skipif(not _HAS_TORCH, reason="PyTorch not installed")


# ---------------------------------------------------------------------------
# 1. Atomic replacement saves (interrupted overwrite must never mix sessions)
# ---------------------------------------------------------------------------


def test_mla_failed_resave_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session

    sdir = tmp_path / "mla_atomic"
    d_c, d_pe, T = 16, 8, 84

    c1 = HorizonMLACache(kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, disk_path=tmp_path / "w1" / "L00", box_block_size=8)
    c2 = HorizonMLACache(kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, disk_path=tmp_path / "w2" / "L00", box_block_size=8)
    try:
        c1.update(mx.ones((1, 1, T, d_c), dtype=mx.float32), mx.ones((1, 1, T, d_pe), dtype=mx.float32))
        c2.update(mx.full((1, 1, T, d_c), 7.0, dtype=mx.float32), mx.full((1, 1, T, d_pe), 7.0, dtype=mx.float32))
        save_mla_session([c1], sdir)

        # Simulate I/O failure right when writing state.npz (AFTER cold blocks of session 2 were written)
        orig_savez = np.savez

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise OSError("Simulated mid-save I/O failure")

        monkeypatch.setattr(np, "savez", _boom)
        with pytest.raises(OSError, match="Simulated"):
            save_mla_session([c2], sdir)
        monkeypatch.setattr(np, "savez", orig_savez)

        # Reload MUST return complete session 1 (ALL 1s on both disk and hot window, ZERO 7s!)
        loaded = load_mla_session(sdir)
        try:
            lc = loaded[0]
            cold_c, _ = lc._gather_cold_indices(np.arange(lc._n_cold, dtype=np.int32))
            assert float(mx.max(mx.abs(cold_c.astype(mx.float32) - 1.0)).item()) < 0.05
            assert float(mx.max(mx.abs(lc.hot_c.astype(mx.float32) - 1.0)).item()) < 0.05
            assert float(mx.max(mx.abs(lc.sink_c.astype(mx.float32) - 1.0)).item()) < 0.05
        finally:
            for x in loaded:
                x.close()
    finally:
        c1.close()
        c2.close()


def test_qwen4_failed_resave_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        save_qwen4_session,
    )

    sdir = tmp_path / "q4_atomic"
    G, r, D, Di = 2, 4, 16, 8
    nb = 8

    c1 = HorizonQwen4LayerCache(n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, disk_path=tmp_path / "q1" / "L00", hot_window=8)
    c2 = HorizonQwen4LayerCache(n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, disk_path=tmp_path / "q2" / "L00", hot_window=8)
    try:
        c1.append_blocks(mx.ones((1, G, nb * r, D)), mx.ones((1, G, nb * r, D)), mx.ones((1, nb, Di)))
        c1.update_hot(mx.ones((1, G, 8, D)), mx.ones((1, G, 8, D)), nb * r)
        c1.offset = nb * r

        c2.append_blocks(mx.full((1, G, nb * r, D), 7.0), mx.full((1, G, nb * r, D), 7.0), mx.full((1, nb, Di), 7.0))
        c2.update_hot(mx.full((1, G, 8, D), 7.0), mx.full((1, G, 8, D), 7.0), nb * r)
        c2.offset = nb * r

        save_qwen4_session([c1], sdir)

        orig_savez = np.savez

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise OSError("Simulated Qwen4 save failure")

        monkeypatch.setattr(np, "savez", _boom)
        with pytest.raises(OSError, match="Simulated Qwen4"):
            save_qwen4_session([c2], sdir)
        monkeypatch.setattr(np, "savez", orig_savez)

        loaded = load_qwen4_session(sdir)
        try:
            lc = loaded[0]
            k_all, _ = lc.read_kv_blocks(np.arange(lc.n_blocks, dtype=np.int32))
            assert float(mx.max(mx.abs(k_all.astype(mx.float32) - 1.0)).item()) < 0.05
            assert float(mx.max(mx.abs(lc.hot_k.astype(mx.float32) - 1.0)).item()) < 0.05
        finally:
            close_qwen4_cache(loaded)
    finally:
        c1.close()
        c2.close()


@_needs_torch
def test_torch_failed_resave_is_atomic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from horizonkv.torch_mla import TorchHorizonMLACache, TorchHorizonMLASession

    sdir = tmp_path / "torch_atomic"
    d_c, d_pe, T = 16, 8, 84
    s1 = TorchHorizonMLASession(num_layers=1, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, box_block_size=8, disk_dir=tmp_path / "tw1", device="cpu", dtype=torch.float32)
    s2 = TorchHorizonMLASession(num_layers=1, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, box_block_size=8, disk_dir=tmp_path / "tw2", device="cpu", dtype=torch.float32)
    try:
        s1[0].update(torch.ones((1, T, d_c)), torch.ones((1, T, d_pe)))
        s2[0].update(torch.full((1, T, d_c), 7.0), torch.full((1, T, d_pe), 7.0))
        s1.save_session(sdir)

        orig_tsave = torch.save

        def _boom(*args: Any, **kwargs: Any) -> Any:
            raise OSError("Simulated Torch hot_state save failure")

        monkeypatch.setattr(torch, "save", _boom)
        with pytest.raises(OSError, match="Simulated Torch"):
            s2.save_session(sdir)
        monkeypatch.setattr(torch, "save", orig_tsave)

        loaded = TorchHorizonMLASession.load_session(sdir, device="cpu")
        try:
            lc = loaded[0]
            cold_c, _, _, _ = lc._gather_cold_indices(np.arange(lc._n_cold, dtype=np.int32))
            assert float((cold_c.float() - 1.0).abs().max().item()) < 0.05
            assert float((lc.hot_c.float() - 1.0).abs().max().item()) < 0.05
        finally:
            loaded.close()
    finally:
        s1.close()
        s2.close()


# ---------------------------------------------------------------------------
# 2. Open-reader re-export uses pinned open FDs (never splices replaced dir)
# ---------------------------------------------------------------------------


def test_mla_open_reader_resaves_own_prefix(tmp_path: Path):
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session

    dir_ab = tmp_path / "ab"
    dir_c = tmp_path / "c"
    d_c, d_pe, T = 16, 8, 84

    ca = HorizonMLACache(kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, disk_path=tmp_path / "ma" / "L00", box_block_size=8)
    cb = HorizonMLACache(kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, disk_path=tmp_path / "mb" / "L00", box_block_size=8)
    try:
        ca.update(mx.ones((1, 1, T, d_c), dtype=mx.float32), mx.ones((1, 1, T, d_pe), dtype=mx.float32))
        cb.update(mx.full((1, 1, T, d_c), 7.0, dtype=mx.float32), mx.full((1, 1, T, d_pe), 7.0, dtype=mx.float32))
        save_mla_session([ca], dir_ab)

        reader_a = load_mla_session(dir_ab)
        try:
            # Replace dir_ab with B (even overwriting canonical paths by removing meta first!)
            shutil.rmtree(dir_ab)
            save_mla_session([cb], dir_ab)

            # Re-export open reader A -> dir_c MUST carry ONLY 1s!
            save_mla_session(reader_a, dir_c)
        finally:
            for x in reader_a:
                x.close()

        loaded_c = load_mla_session(dir_c)
        try:
            cold_c, _ = loaded_c[0]._gather_cold_indices(np.arange(loaded_c[0]._n_cold, dtype=np.int32))
            assert float(mx.max(mx.abs(cold_c.astype(mx.float32) - 1.0)).item()) < 0.05
            assert float(mx.max(mx.abs(loaded_c[0].hot_c.astype(mx.float32) - 1.0)).item()) < 0.05
        finally:
            for x in loaded_c:
                x.close()
    finally:
        ca.close()
        cb.close()


@_needs_torch
def test_torch_open_reader_resaves_own_prefix(tmp_path: Path):
    from horizonkv.torch_mla import TorchHorizonMLASession

    dir_ab = tmp_path / "t_ab"
    dir_c = tmp_path / "t_c"
    d_c, d_pe, T = 16, 8, 84

    sa = TorchHorizonMLASession(num_layers=1, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, box_block_size=8, disk_dir=tmp_path / "ta", device="cpu", dtype=torch.float32)
    sb = TorchHorizonMLASession(num_layers=1, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, box_block_size=8, disk_dir=tmp_path / "tb", device="cpu", dtype=torch.float32)
    try:
        sa[0].update(torch.ones((1, T, d_c)), torch.ones((1, T, d_pe)))
        sb[0].update(torch.full((1, T, d_c), 7.0), torch.full((1, T, d_pe), 7.0))
        sa.save_session(dir_ab)

        reader_a = TorchHorizonMLASession.load_session(dir_ab, device="cpu")
        try:
            shutil.rmtree(dir_ab)
            sb.save_session(dir_ab)
            reader_a.save_session(dir_c)
        finally:
            reader_a.close()

        loaded_c = TorchHorizonMLASession.load_session(dir_c, device="cpu")
        try:
            cold_c, _, _, _ = loaded_c[0]._gather_cold_indices(np.arange(loaded_c[0]._n_cold, dtype=np.int32))
            assert float((cold_c.float() - 1.0).abs().max().item()) < 0.05
            assert float((loaded_c[0].hot_c.float() - 1.0).abs().max().item()) < 0.05
        finally:
            loaded_c.close()
    finally:
        sa.close()
        sb.close()


# ---------------------------------------------------------------------------
# 3. Live writer rollback / append after in-place save cannot erase checkpoint
# ---------------------------------------------------------------------------


def test_mla_live_rollback_after_inplace_save(tmp_path: Path):
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session

    sdir = tmp_path / "inplace_mla"
    d_c, d_pe, T = 16, 8, 84
    c = HorizonMLACache(kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=16, disk_path=sdir / "nvme" / "L00", box_block_size=8)
    try:
        c.update(mx.ones((1, 1, T, d_c), dtype=mx.float32), mx.ones((1, 1, T, d_pe), dtype=mx.float32))
        save_mla_session([c], sdir)
        # Roll back live writer completely to 0!
        c.truncate(0)
        assert c.offset == 0

        # Persisted session MUST still reload cleanly at T=84!
        loaded = load_mla_session(sdir)
        try:
            assert loaded[0].offset == T
            cold_c, _ = loaded[0]._gather_cold_indices(np.arange(loaded[0]._n_cold, dtype=np.int32))
            assert float(mx.max(mx.abs(cold_c.astype(mx.float32) - 1.0)).item()) < 0.05
        finally:
            for x in loaded:
                x.close()
    finally:
        c.close()


# ---------------------------------------------------------------------------
# 4. Skewed layer offsets & HF dimension-mismatch rejection
# ---------------------------------------------------------------------------


def test_skewed_layer_offsets_rejected_all_backends(tmp_path: Path):
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, load_qwen4_session, save_qwen4_session

    # MLX MLA skewed save & tampered load
    m0 = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=16, disk_path=tmp_path / "ms0" / "L00", box_block_size=8)
    m1 = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=16, disk_path=tmp_path / "ms1" / "L01", box_block_size=8)
    try:
        m0.update(mx.ones((1, 1, 84, 16)), mx.ones((1, 1, 84, 8)))
        m1.update(mx.ones((1, 1, 40, 16)), mx.ones((1, 1, 40, 8)))
        with pytest.raises(ValueError, match="disagree|skewed"):
            save_mla_session([m0, m1], tmp_path / "mla_skew")
        # Save consistent, then tamper meta.json with skewed offsets -> load MUST reject
        m1.update(mx.ones((1, 1, 44, 16)), mx.ones((1, 1, 44, 8)))
        save_mla_session([m0, m1], tmp_path / "mla_ok")
        mp = tmp_path / "mla_ok" / "meta.json"
        md = json.loads(mp.read_text())
        md["layers"][1]["offset"] = 40
        mp.write_text(json.dumps(md))
        with pytest.raises(ValueError, match="disagree|skewed"):
            load_mla_session(tmp_path / "mla_ok")
    finally:
        m0.close()
        m1.close()

    # Qwen4 skewed save & tampered load
    q0 = HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, disk_path=tmp_path / "qs0" / "L00", hot_window=8)
    q1 = HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, disk_path=tmp_path / "qs1" / "L01", hot_window=8)
    try:
        q0.offset = 84
        q1.offset = 40
        with pytest.raises(ValueError, match="skewed"):
            save_qwen4_session([q0, q1], tmp_path / "q4_skew")
        q1.offset = 84
        save_qwen4_session([q0, q1], tmp_path / "q4_ok")
        qp = tmp_path / "q4_ok" / "meta.json"
        qd = json.loads(qp.read_text())
        qd["layers"][1]["offset"] = 40
        qp.write_text(json.dumps(qd))
        with pytest.raises(ValueError, match="skewed"):
            load_qwen4_session(tmp_path / "q4_ok")
    finally:
        q0.close()
        q1.close()


@_needs_torch
def test_torch_skewed_offsets_and_hf_dim_mismatch_rejected(tmp_path: Path):
    from horizonkv.torch_mla import TorchHorizonMLASession, wrap_hf_deepseek_mla

    sess = TorchHorizonMLASession(num_layers=2, kv_lora_rank=64, qk_rope_head_dim=16, sink=4, hot_window=16, box_block_size=8, disk_dir=tmp_path / "ts", device="cpu", dtype=torch.float32)
    try:
        sess[0].update(torch.ones((1, 84, 64)), torch.ones((1, 84, 16)))
        sess[1].update(torch.ones((1, 40, 64)), torch.ones((1, 40, 16)))
        with pytest.raises(ValueError, match="disagree|skewed"):
            sess.save_session(tmp_path / "t_skew")
        sess[1].update(torch.ones((1, 44, 64)), torch.ones((1, 44, 16)))
        sess.save_session(tmp_path / "t_good_64")
        # Tamper meta with skewed offsets -> load rejects
        tp = tmp_path / "t_good_64" / "session_meta.json"
        orig_text = tp.read_text()
        td = json.loads(orig_text)
        td["layers"][1]["offset"] = 40
        tp.write_text(json.dumps(td))
        with pytest.raises(ValueError, match="disagree|skewed"):
            TorchHorizonMLASession.load_session(tmp_path / "t_good_64", device="cpu")
        tp.write_text(orig_text)
    finally:
        sess.close()

    # Build tiny fake HF DeepSeek MLA model with latent width 32 and try attaching a width-64 session
    class _FakeHFMLA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.kv_lora_rank = 32
            self.qk_rope_head_dim = 16
            self.qk_nope_head_dim = 16
            self.v_head_dim = 16
            self.num_heads = 2
            self.q_lora_rank = None
            self.kv_a_proj_with_mqa = torch.nn.Linear(32, 32 + 16, bias=False)
            self.kv_a_layernorm = torch.nn.LayerNorm(32)
            self.kv_b_proj = torch.nn.Linear(32, 2 * (16 + 16), bias=False)
            self.q_proj = torch.nn.Linear(32, 2 * (16 + 16), bias=False)
            self.o_proj = torch.nn.Linear(2 * 16, 32, bias=False)

    class _FakeLayer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.self_attn = _FakeHFMLA()

    class _FakeModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.layers = torch.nn.ModuleList([_FakeLayer(), _FakeLayer()])

    model = _FakeModel()
    orig_attn0 = model.model.layers[0].self_attn
    with pytest.raises(ValueError, match="kv_lora_rank|d_c|dim|mismatch"):
        wrap_hf_deepseek_mla(model, session_dir=tmp_path / "t_good_64", resume=True, device="cpu")
    # Model MUST remain completely unmutated on rejection!
    assert model.model.layers[0].self_attn is orig_attn0


# ---------------------------------------------------------------------------
# 5. RAM-tier deepcopy / LRUPromptCache reuse across all three MLX families
# ---------------------------------------------------------------------------


def test_ram_deepcopy_all_three_mlx_families():
    from horizonkv.gqa_cache import HorizonGQACache
    from horizonkv.mla import HorizonMLACache
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    # (a) GQA RAM cache with populated cold L4 archive
    gqa = HorizonGQACache(n_q=4, n_kv=2, head_dim=32, hot_window=8, sink=2, k_ep=4, disk_dir=None, box_block_size=4)
    q = mx.random.normal((4, 32, 32))
    k = mx.random.normal((2, 32, 32))
    v = mx.random.normal((2, 32, 32))
    gqa.layer_state.forward_chunk(q, k, q, k, v, query_l4=False)
    assert any(a is not None and a.n_tok > 0 for a in gqa.layer_state.l4_archives)
    gqa_clone = copy.deepcopy(gqa)
    assert gqa_clone.offset == gqa.offset
    for a1, a2 in zip(gqa.layer_state.l4_archives, gqa_clone.layer_state.l4_archives):
        assert a1 is not None and a2 is not None
        assert a2.n_tok == a1.n_tok and a2.n_tok > 0

    # (b) MLA RAM cache with populated cold L4 tier
    mla = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=8, disk_path=None, box_block_size=4)
    mla.update(mx.random.normal((1, 1, 40, 16)), mx.random.normal((1, 1, 40, 8)))
    assert mla._n_cold > 0
    mla_clone = copy.deepcopy(mla)
    assert mla_clone.offset == 40 and mla_clone._n_cold == mla._n_cold
    c_orig, _ = mla._gather_cold_indices(np.arange(mla._n_cold, dtype=np.int32))
    c_dup, _ = mla_clone._gather_cold_indices(np.arange(mla_clone._n_cold, dtype=np.int32))
    assert float(mx.max(mx.abs(c_orig.astype(mx.float32) - c_dup.astype(mx.float32))).item()) < 1e-5

    # (c) Qwen4 plain RAM cache AND RAM snapshot with additional overlay blocks
    q4 = HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, disk_path=None, hot_window=8)
    q4.append_blocks(mx.ones((1, 2, 16, 16)), mx.ones((1, 2, 16, 16)), mx.ones((1, 4, 8)))
    q4.offset = 16
    q4_clone = copy.deepcopy(q4)
    assert q4_clone.n_blocks == 4

    snap = q4.snapshot()
    snap.append_blocks(mx.full((1, 2, 8, 16), 3.0), mx.full((1, 2, 8, 16), 3.0), mx.full((1, 2, 8), 3.0))
    snap.offset = 24
    snap_clone = copy.deepcopy(snap)
    assert snap_clone.n_blocks == 6
    k_sc, _ = snap_clone.read_kv_blocks(np.arange(6, dtype=np.int32))
    assert float(mx.max(mx.abs(k_sc[:, :, :16, :].astype(mx.float32) - 1.0)).item()) < 0.05
    assert float(mx.max(mx.abs(k_sc[:, :, 16:, :].astype(mx.float32) - 3.0)).item()) < 0.05


# ---------------------------------------------------------------------------
# 6. Custom attention masks across all three MLX wrappers + PyTorch integer mask
# ---------------------------------------------------------------------------


def test_custom_masks_enforced_all_three_mlx_wrappers():
    from horizonkv.gqa_cache import HorizonGQAAttention, HorizonGQACache
    from horizonkv.mla import HorizonMLAAttention, HorizonMLACache, mla_absorbed_attention
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4Attention, HorizonQwen4LayerCache

    mx.random.seed(42)
    L = 8
    # Causal mask with key 0 completely blocked for all queries >= 1
    base_causal = mx.arange(L)[:, None] >= mx.arange(L)[None, :]
    block_k0 = mx.array([False] + [True] * (L - 1), dtype=mx.bool_)[None, :]
    mask_bool = (base_causal & block_k0)[None, None, :, :]  # (1, 1, L, L)

    # (a) GQA wrapper
    class _MiniGQA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = 4
            self.n_kv_heads = 2
            self.head_dim = 16
            self.scale = 16**-0.5
            self.q_proj = nn.Linear(32, 4 * 16, bias=False)
            self.k_proj = nn.Linear(32, 2 * 16, bias=False)
            self.v_proj = nn.Linear(32, 2 * 16, bias=False)
            self.o_proj = nn.Linear(4 * 16, 32, bias=False)
            self.rope = nn.RoPE(16)

    gqa_mod = HorizonGQAAttention(_MiniGQA())
    x1 = mx.random.normal((1, L, 32))
    x2 = mx.concatenate([x1[:, :1, :] + 10.0, x1[:, 1:, :]], axis=1)
    c1 = HorizonGQACache(n_q=4, n_kv=2, head_dim=16, hot_window=32, sink=2, k_ep=8, disk_dir=None)
    c2 = HorizonGQACache(n_q=4, n_kv=2, head_dim=16, hot_window=32, sink=2, k_ep=8, disk_dir=None)
    y1 = gqa_mod(x1, mask=mask_bool, cache=c1)
    y2 = gqa_mod(x2, mask=mask_bool, cache=c2)
    mx.eval(y1, y2)
    assert float(mx.max(mx.abs(y1[0, -1] - y2[0, -1])).item()) < 1e-5
    with pytest.raises(ValueError, match="Unsupported attention mask"):
        gqa_mod(x1, mask="sliding_window_bogus", cache=HorizonGQACache(n_q=4, n_kv=2, head_dim=16))

    # (b) MLA wrapper + all-masked row zeroing in mla_absorbed_attention
    class _MiniMLA(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.num_heads = 2
            self.kv_lora_rank = 16
            self.qk_nope_head_dim = 8
            self.qk_rope_head_dim = 8
            self.q_head_dim = 16
            self.v_head_dim = 8
            self.scale = (8 + 8) ** -0.5
            self.q_proj = nn.Linear(32, 2 * 16, bias=False)
            self.kv_a_proj_with_mqa = nn.Linear(32, 16 + 8, bias=False)
            self.kv_a_layernorm = nn.RMSNorm(16)
            self.embed_q = nn.MultiLinear(8, 16, 2) if hasattr(nn, "MultiLinear") else None
            self.unembed_out = nn.MultiLinear(16, 8, 2) if hasattr(nn, "MultiLinear") else None
            self.kv_b_proj = nn.Linear(16, 2 * (8 + 8), bias=False)
            self.o_proj = nn.Linear(2 * 8, 32, bias=False)
            self.rope = nn.RoPE(8)

    # Check mla_absorbed_attention directly on all-masked row -> exact zeros (no mean leak!)
    q_na = mx.ones((1, 2, 1, 16))
    q_pe = mx.ones((1, 2, 1, 8))
    c_kv = mx.full((1, 1, 4, 16), 5.0)
    k_pe = mx.ones((1, 1, 4, 8))
    all_false = mx.zeros((1, 1, 1, 4), dtype=mx.bool_)
    out_zero = mla_absorbed_attention(q_na, q_pe, c_kv, k_pe, scale=0.25, mask=all_false)
    mx.eval(out_zero)
    assert float(mx.max(mx.abs(out_zero)).item()) == 0.0

    mla_orig = _MiniMLA()
    # Use V3 MultiLinear-compatible embed_q / unembed_out supporting transpose kwarg
    if mla_orig.embed_q is None:
        w_uk = mx.random.normal((2, 8, 16)) * 0.1
        w_uv = mx.random.normal((2, 16, 8)) * 0.1
        mla_orig.embed_q = lambda t, transpose=True: (
            mx.matmul(t, w_uk) if transpose else mx.matmul(t, w_uk.swapaxes(-1, -2))
        )
        mla_orig.unembed_out = lambda t, transpose=True: (
            mx.matmul(t, w_uv) if transpose else mx.matmul(t, w_uv.swapaxes(-1, -2))
        )
    mla_mod = HorizonMLAAttention(mla_orig)
    mc1 = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=32, disk_path=None)
    mc2 = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=32, disk_path=None)
    my1 = mla_mod(x1, mask=mask_bool, cache=mc1)
    my2 = mla_mod(x2, mask=mask_bool, cache=mc2)
    mx.eval(my1, my2)
    assert float(mx.max(mx.abs(my1[0, -1] - my2[0, -1])).item()) < 1e-5

    # (c) Qwen4 wrapper
    class _MiniIndexer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.compress_ratio = 4
            self.token_budget = 64
            self.block_topk = 16
            self.n_heads = 2
            self.head_dim = 8
            self.index_qk_proj = nn.Linear(32, 2 * 8 + 8, bias=False)
            self.q_layernorm = nn.RMSNorm(8)
            self.k_layernorm = nn.RMSNorm(8)
            self.rope = nn.RoPE(8)
            self.block_rope = nn.RoPE(8)

    class _MiniQwen4Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = 4
            self.n_kv_heads = 2
            self.head_dim = 16
            self.scale = 16**-0.5
            self.q_proj = nn.Linear(32, 4 * 16 * 2, bias=False)
            self.k_proj = nn.Linear(32, 2 * 16, bias=False)
            self.v_proj = nn.Linear(32, 2 * 16, bias=False)
            self.o_proj = nn.Linear(4 * 16, 32, bias=False)
            self.q_norm = nn.RMSNorm(16)
            self.k_norm = nn.RMSNorm(16)
            self.rope = nn.RoPE(16)
            self.indexer = _MiniIndexer()

    q4_mod = HorizonQwen4Attention(_MiniQwen4Attn())
    qc1 = HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, disk_path=None, hot_window=32)
    qc2 = HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, disk_path=None, hot_window=32)
    qy1 = q4_mod(x1, mask=mask_bool, cache=qc1)
    qy2 = q4_mod(x2, mask=mask_bool, cache=qc2)
    mx.eval(qy1, qy2)
    assert float(mx.max(mx.abs(qy1[0, -1] - qy2[0, -1])).item()) < 1e-5
    with pytest.raises(ValueError, match="Unsupported attention mask"):
        q4_mod(x1, mask="unknown_mask", cache=HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4))


@_needs_torch
def test_torch_integer_mask_matches_boolean_mask():
    from horizonkv.torch_mla import torch_mla_absorbed_attention

    q_na = torch.ones((1, 2, 1, 8))
    q_pe = torch.ones((1, 2, 1, 4))
    c_kv = torch.tensor([[[[1.0] * 8, [5.0] * 8]]])
    k_pe = torch.ones((1, 1, 2, 4))
    m_int = torch.tensor([[1, 0]], dtype=torch.long)
    m_bool = torch.tensor([[True, False]], dtype=torch.bool)
    out_int = torch_mla_absorbed_attention(q_na, q_pe, c_kv, k_pe, scale=0.25, mask=m_int)
    out_bool = torch_mla_absorbed_attention(q_na, q_pe, c_kv, k_pe, scale=0.25, mask=m_bool)
    assert torch.allclose(out_int, out_bool, atol=1e-6)
    assert torch.allclose(out_int, torch.ones_like(out_int), atol=1e-5)


# ---------------------------------------------------------------------------
# 7. PyTorch multi-token update clears stale decode selection
# ---------------------------------------------------------------------------


@_needs_torch
def test_torch_multitoken_update_clears_stale_decode_selection(tmp_path: Path):
    from horizonkv.torch_mla import TorchHorizonMLACache

    d_c, d_pe = 16, 8
    c = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=2,
        hot_window=4,
        box_block_size=4,
        box_top_blocks=2,
        top_tokens=2,
        expand_lo=0,
        expand_hi=0,
        refresh_interval=32,
        disk_path=tmp_path / "stale" / "L00",
        device="cpu",
        dtype=torch.float32,
    )
    try:
        target = torch.zeros((d_c,), dtype=torch.float32)
        target[0] = 1.0
        # Populate 16 tokens with weak needle at pos 4
        c_init = torch.zeros((1, 16, d_c))
        c_init[0, 4] = target * 2.0
        c.update(c_init, torch.zeros((1, 16, d_pe)))

        q_na = target.view(1, 1, 1, d_c)
        q_pe = torch.zeros((1, 1, 1, d_pe))
        _, _, pos1 = c.fetch_active_latents(q_na, q_pe, query_l4=True, return_positions=True)
        assert 4 in pos1.tolist()

        # Direct 64-token bulk append containing a MUCH stronger key at pos 60 (16 + 44)
        c_bulk = torch.zeros((1, 64, d_c))
        c_bulk[0, 44] = target * 20.0
        c.update(c_bulk, torch.zeros((1, 64, d_pe)))

        # Next cached query MUST refresh and find pos 60 (NOT stale pos 4 only!)
        _, _, pos2 = c.fetch_active_latents(q_na, q_pe, query_l4=True, return_positions=True)
        assert 60 in pos2.tolist()
    finally:
        c.close()


# ---------------------------------------------------------------------------
# 8. MLX MLA batch>1 rejection & vLLM incomplete layer map rejection
# ---------------------------------------------------------------------------


def test_mla_update_rejects_batch_gt_1_and_bad_dims():
    from horizonkv.mla import HorizonMLACache

    c = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=8, disk_path=None)
    with pytest.raises(ValueError, match="batch_size == 1"):
        c.update(mx.ones((2, 1, 8, 16)), mx.ones((2, 1, 8, 8)))
    with pytest.raises(ValueError, match="dim mismatch"):
        c.update(mx.ones((1, 1, 8, 32)), mx.ones((1, 1, 8, 8)))
    with pytest.raises(ValueError, match="length"):
        c.update(mx.ones((1, 1, 8, 16)), mx.ones((1, 1, 6, 8)))


@_needs_torch
def test_vllm_full_restore_rejects_incomplete_kv_caches_map(tmp_path: Path):
    from horizonkv.vllm_connector import (
        HorizonKVConnector,
        HorizonKVConnectorConfig,
        KVConnectorRole,
    )

    d_c, d_pe, T, block_size = 16, 8, 64, 16
    cfg = HorizonKVConnectorConfig(
        nvme_dir=tmp_path / "vllm_inc",
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        num_layers=2,
        sink=4,
        hot_window=16,
        box_block_size=8,
        vllm_block_size=block_size,
        mode="full_restore",
        device="cpu",
        dtype=torch.float32,
    )
    toks = list(range(1000, 1000 + T))
    with HorizonKVConnector(cfg, role=KVConnectorRole.WORKER) as conn:
        # Save a 2-layer prefix session
        conn.schedule_save("src", toks)
        meta_s = conn.build_connector_meta(scheduler_output=None)
        conn.bind_connector_metadata(meta_s)
        for li in range(2):
            conn.save_kv_layer(
                f"model.layers.{li}.self_attn",
                (torch.randn((T, d_c)), torch.randn((T, d_pe))),
                attn_metadata={"request_id": "src"},
            )
        conn.wait_for_save()
        conn.clear_connector_metadata()

        m, _ = conn.get_num_new_matched_tokens("req-inc", toks + [9999], 0)
        assert m == T
        conn.update_state_after_alloc("req-inc", list(range(T // block_size)), m)
        meta = conn.build_connector_meta()
        conn.bind_connector_metadata(meta)

        # Supply ONLY layer 0 out of 2 required layers -> MUST raise ValueError and leave request unloaded!
        incomplete_kv = {
            "model.layers.0.self_attn": torch.zeros((T // block_size, block_size, d_c + d_pe), dtype=torch.float32)
        }
        with pytest.raises(ValueError, match="Incomplete kv_caches"):
            conn.start_load_kv(forward_context={"kv_caches": incomplete_kv})
        assert "req-inc" not in conn._loaded_sessions
        assert "req-inc" not in conn._step_loaded_req_ids
        assert float(incomplete_kv["model.layers.0.self_attn"].abs().max().item()) == 0.0
        conn.clear_connector_metadata()


# ---------------------------------------------------------------------------
# 9. Resumed Qwen4 sessions stay O(1) Host RAM across 16K+ appended tokens
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("encrypted", [False, True])
def test_qwen4_resumed_session_o1_host_ram(tmp_path: Path, encrypted: bool):
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        save_qwen4_session,
    )

    key = b"K" * 32 if encrypted else None
    sdir = tmp_path / f"q4_resumed_{'enc' if encrypted else 'plain'}"
    sdir2 = tmp_path / f"q4_resumed_resave_{'enc' if encrypted else 'plain'}"
    G, r, D, Di = 2, 4, 256, 128

    c0 = HorizonQwen4LayerCache(
        n_kv_heads=G,
        head_dim=D,
        idx_dim=Di,
        compress_ratio=r,
        disk_path=tmp_path / f"init_{encrypted}" / "L00",
        hot_window=8,
        encrypt_l4=encrypted,
        encryption_key=key,
    )
    try:
        # 256 tokens = 64 blocks = 1 complete super-box
        nb_init = 64
        c0.append_blocks(mx.ones((1, G, nb_init * r, D)), mx.ones((1, G, nb_init * r, D)), mx.ones((1, nb_init, Di)))
        c0.offset = nb_init * r
        save_qwen4_session([c0], sdir, encryption_key=key)
    finally:
        c0.close()

    loaded = load_qwen4_session(sdir, encryption_key=key, require_encryption=encrypted)
    try:
        lc = loaded[0]
        base_disk = lc.disk_bytes()
        assert lc.host_bytes() == 0

        # Append 16,384 tokens (4,096 blocks = 64 super-boxes) in 256-block chunks!
        chunk_blks = 256
        for step in range(16):
            val = float((step % 5) + 2)
            lc.append_blocks(
                mx.full((1, G, chunk_blks * r, D), val),
                mx.full((1, G, chunk_blks * r, D), val),
                mx.full((1, chunk_blks, Di), val),
            )
            lc.offset += chunk_blks * r

        # Host RAM MUST remain strictly O(1) (0 B on 64-block boundary; << 32 KiB always!), NOT 17+ MiB!
        assert lc.host_bytes() <= 32 * 1024, f"Resumed Qwen4 host_bytes grew to {lc.host_bytes()} B!"
        assert lc.disk_bytes() > base_disk * 50

        # Spot-check reads spanning base (block 0) and delta (last block)
        k_both, _ = lc.read_kv_blocks(np.array([0, lc.n_blocks - 1], dtype=np.int32))
        assert float(mx.max(mx.abs(k_both[:, :, :r, :].astype(mx.float32) - 1.0)).item()) < 0.05
        expected_last = float(((15) % 5) + 2)
        assert float(mx.max(mx.abs(k_both[:, :, r:, :].astype(mx.float32) - expected_last)).item()) < 0.1

        # Re-save resumed session (base + delta) and reload to verify exact end-to-end persistence!
        save_qwen4_session(loaded, sdir2, encryption_key=key)
    finally:
        close_qwen4_cache(loaded)

    reloaded = load_qwen4_session(sdir2, encryption_key=key, require_encryption=encrypted)
    try:
        rc = reloaded[0]
        assert rc.n_blocks == 64 + 4096
        k_check, _ = rc.read_kv_blocks(np.array([0, rc.n_blocks - 1], dtype=np.int32))
        assert float(mx.max(mx.abs(k_check[:, :, :r, :].astype(mx.float32) - 1.0)).item()) < 0.05
        assert float(mx.max(mx.abs(k_check[:, :, r:, :].astype(mx.float32) - float(((15) % 5) + 2))).item()) < 0.1
    finally:
        close_qwen4_cache(reloaded)


# ---------------------------------------------------------------------------
# 10. PyTorch first prefill tiles query dimension (zero quadratic LxL matrix)
# ---------------------------------------------------------------------------


@_needs_torch
def test_torch_first_prefill_tiles_scores_and_matches_dense(monkeypatch: pytest.MonkeyPatch):
    import horizonkv.torch_mla as tmla

    torch.manual_seed(7)
    H, L, d_c, d_pe = 4, 512, 32, 16
    q_na = torch.randn((1, H, L, d_c))
    q_pe = torch.randn((1, H, L, d_pe))
    c_kv = torch.randn((1, 1, L, d_c))
    k_pe = torch.randn((1, 1, L, d_pe))

    # Spy on torch.matmul inside torch_mla to prove NO score tensor with > 128 query rows is formed!
    max_q_rows = {"seen": 0}
    real_matmul = torch.matmul

    def _spy_matmul(a: torch.Tensor, b: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        out = real_matmul(a, b, *args, **kwargs)
        if out.ndim == 4 and out.shape[-1] == L and out.shape[1] == H:
            max_q_rows["seen"] = max(max_q_rows["seen"], int(out.shape[2]))
        return out

    monkeypatch.setattr(tmla.torch, "matmul", _spy_matmul)
    out_tiled = tmla.torch_mla_absorbed_attention(q_na, q_pe, c_kv, k_pe, scale=(d_c + d_pe) ** -0.5, mask="causal")
    monkeypatch.setattr(tmla.torch, "matmul", real_matmul)

    assert 0 < max_q_rows["seen"] <= 128, f"Expected tiled query dim <= 128, saw {max_q_rows['seen']}"

    # Verify exact numerical parity against dense causal reference!
    sc = (real_matmul(q_na, c_kv.transpose(-1, -2)) + real_matmul(q_pe, k_pe.transpose(-1, -2))) * ((d_c + d_pe) ** -0.5)
    cm = torch.tril(torch.ones((L, L), dtype=torch.bool))
    sc = sc.masked_fill(~cm[None, None], float("-inf"))
    ref = real_matmul(torch.softmax(sc, dim=-1), c_kv)
    assert torch.allclose(out_tiled, ref, atol=1e-5, rtol=1e-4)


# ---------------------------------------------------------------------------
# 11. Public Qwen4 alias registration on `import horizonkv`
# ---------------------------------------------------------------------------


def test_import_horizonkv_exposes_and_runs_register_qwen4():
    import horizonkv

    try:
        from mlx_lm.models import MODEL_REMAPPING
    except ImportError:
        from mlx_lm.utils import MODEL_REMAPPING

    assert hasattr(horizonkv, "register_qwen4")
    assert MODEL_REMAPPING.get("qwen4_moe") == "qwen4_exp"
    assert MODEL_REMAPPING.get("qwen4_moe_text") == "qwen4_exp"


# ---------------------------------------------------------------------------
# 12. GQA detection rejects gated projections (e.g. Qwen3.5 2*n_heads*head_dim)
# ---------------------------------------------------------------------------


def test_gqa_detection_rejects_gated_q_proj():
    from horizonkv.gqa_cache import is_standard_gqa_attention

    class _GatedQwen35Attn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = 8
            self.n_kv_heads = 2
            self.head_dim = 256
            # Gated q_proj outputs 2 * n_heads * head_dim (query + gate)
            self.q_proj = nn.Linear(1024, 2 * 8 * 256, bias=False)
            self.k_proj = nn.Linear(1024, 2 * 256, bias=False)
            self.v_proj = nn.Linear(1024, 2 * 256, bias=False)
            self.o_proj = nn.Linear(8 * 256, 1024, bias=False)

    class _StdLlamaAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = 8
            self.n_kv_heads = 2
            self.head_dim = 128
            self.q_proj = nn.Linear(1024, 8 * 128, bias=False)
            self.k_proj = nn.Linear(1024, 2 * 128, bias=False)
            self.v_proj = nn.Linear(1024, 2 * 128, bias=False)
            self.o_proj = nn.Linear(8 * 128, 1024, bias=False)

    assert is_standard_gqa_attention(_GatedQwen35Attn()) is False
    assert is_standard_gqa_attention(_StdLlamaAttn()) is True


# ---------------------------------------------------------------------------
# 13. CLI chat memory hygiene & honest `hkv info` vLLM status
# ---------------------------------------------------------------------------


def test_cli_chat_int_ids_and_honest_vllm_info():
    from horizonkv.cli import _record_chat_turn_committed_ids, format_info

    # Accepts plain integer token IDs (zero GenerationResponse/logprobs retention!)
    out = _record_chat_turn_committed_ids([10, 20, 30], [40, 50, 60], actual_cache_offset=6)
    assert out == [10, 20, 30, 40, 50, 60]

    # When vLLM is not installed, `hkv info` MUST NOT mark adapter #6 as `[OK]`!
    info_txt = format_info()
    if "vLLM         : not installed" in info_txt:
        vllm_line = next(ln for ln in info_txt.splitlines() if "vLLM v1 Connector" in ln)
        assert "[OK]" not in vllm_line
        assert "FALLBACK" in vllm_line or "OPTIONAL" in vllm_line


# ---------------------------------------------------------------------------
# 14. 64K coding eval anchor validation & field-bound swapped-answer rejection
# ---------------------------------------------------------------------------


def test_coding_eval_dry_run_and_swapped_answers_fail():
    import importlib.util

    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "eval_coding_agent_45", repo_root / "scripts" / "45_eval_coding_agent.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)

    # All 12 verbatim anchors MUST validate on the live repository tree!
    ctx = mod.build_repo_context(repo_root, target_tokens=65536)
    assert ctx.total_tokens > 32000

    # All 12 gold answers MUST score 100%
    for q in mod.CODING_QUESTIONS:
        res = mod.grade_answer(q, q.gold_answer)
        assert res["passed"] is True, f"{q.qid} gold_answer failed: {res}"

    # Swapped Q01 values (refresh_interval=48, _F_NOCACHE=32) MUST FAIL!
    q01 = next(q for q in mod.CODING_QUESTIONS if q.qid == "Q01")
    swapped_q01 = "L4Config.refresh_interval defaults to 48 and _F_NOCACHE falls back to 32."
    assert mod.grade_answer(q01, swapped_q01)["passed"] is False

    # Swapped Q02 values MUST FAIL!
    q02 = next(q for q in mod.CODING_QUESTIONS if q.qid == "Q02")
    swapped_q02 = "box_block_size=48, box_top_blocks=16, expand_lo=4, expand_hi=-1."
    assert mod.grade_answer(q02, swapped_q02)["passed"] is False


# ---------------------------------------------------------------------------
# 15. Receipt verifier catches spoofed summary hit counts
# ---------------------------------------------------------------------------


def test_verify_receipts_catches_spoofed_hits(tmp_path: Path):
    import importlib.util

    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        "verify_receipts_mod", repo_root / "scripts" / "verify_receipts.py"
    )
    assert spec is not None and spec.loader is not None
    vr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vr)

    # Create a disposable repo copy where all 8 1M probes are flipped to hit=False + pred=""
    fake_root = tmp_path / "repo"
    (fake_root / "reports").mkdir(parents=True)
    shutil.copy2(repo_root / "README.md", fake_root / "README.md")
    for p in (repo_root / "reports").glob("*.json"):
        shutil.copy2(p, fake_root / "reports" / p.name)
    hkv_p = fake_root / "reports" / "phase8_qwen4_35b_1m_receipt.json"
    data = json.loads(hkv_p.read_text())
    for pr in data["probes"]:
        pr["hit"] = False
        pr["pred"] = ""
    hkv_p.write_text(json.dumps(data))

    errs = vr.verify_all(fake_root)
    assert any("recomputed hits=0 != declared hits=8" in e for e in errs), f"Missed spoofed hits! errs={errs}"


def test_qwen4_open_reader_resaves_own_prefix_and_inplace_freeze(tmp_path: Path):
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        save_qwen4_session,
    )

    dir_ab = tmp_path / "q4_ab"
    dir_c = tmp_path / "q4_c"
    G, r, D, Di, nb = 2, 4, 16, 8, 8

    ca = HorizonQwen4LayerCache(n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, disk_path=tmp_path / "qa" / "L00", hot_window=8)
    cb = HorizonQwen4LayerCache(n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, disk_path=tmp_path / "qb" / "L00", hot_window=8)
    try:
        ca.append_blocks(mx.ones((1, G, nb * r, D)), mx.ones((1, G, nb * r, D)), mx.ones((1, nb, Di)))
        ca.update_hot(mx.ones((1, G, 8, D)), mx.ones((1, G, 8, D)), nb * r)
        ca.offset = nb * r
        cb.append_blocks(mx.full((1, G, nb * r, D), 7.0), mx.full((1, G, nb * r, D), 7.0), mx.full((1, nb, Di), 7.0))
        cb.update_hot(mx.full((1, G, 8, D), 7.0), mx.full((1, G, 8, D), 7.0), nb * r)
        cb.offset = nb * r

        save_qwen4_session([ca], dir_ab)
        reader_a = load_qwen4_session(dir_ab)
        try:
            shutil.rmtree(dir_ab)
            save_qwen4_session([cb], dir_ab)
            save_qwen4_session(reader_a, dir_c)
        finally:
            close_qwen4_cache(reader_a)

        loaded_c = load_qwen4_session(dir_c)
        try:
            k_c, _ = loaded_c[0].read_kv_blocks(np.arange(loaded_c[0].n_blocks, dtype=np.int32))
            assert float(mx.max(mx.abs(k_c.astype(mx.float32) - 1.0)).item()) < 0.05
        finally:
            close_qwen4_cache(loaded_c)

        # In-place save freezes live writer O_RDONLY so subsequent appends hit deltas without mutating saved files!
        inplace_dir = tmp_path / "q4_inplace"
        ci = HorizonQwen4LayerCache(n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, disk_path=inplace_dir / "L00", hot_window=8)
        try:
            ci.append_blocks(mx.ones((1, G, nb * r, D)), mx.ones((1, G, nb * r, D)), mx.ones((1, nb, Di)))
            ci.update_hot(mx.ones((1, G, 8, D)), mx.ones((1, G, 8, D)), nb * r)
            ci.offset = nb * r
            save_qwen4_session([ci], inplace_dir)
            assert ci._readonly_base is True
            # Append more blocks on live writer -> MUST go to temp delta, NOT overwrite L00.kv!
            ci.append_blocks(mx.full((1, G, nb * r, D), 5.0), mx.full((1, G, nb * r, D), 5.0), mx.full((1, nb, Di), 5.0))
            ci.offset += nb * r
            assert ci.host_bytes() <= 32 * 1024
        finally:
            ci.close()

        reloaded = load_qwen4_session(inplace_dir)
        try:
            assert reloaded[0].n_blocks == nb and reloaded[0].offset == nb * r
            k_r, _ = reloaded[0].read_kv_blocks(np.arange(nb, dtype=np.int32))
            assert float(mx.max(mx.abs(k_r.astype(mx.float32) - 1.0)).item()) < 0.05
        finally:
            close_qwen4_cache(reloaded)
    finally:
        ca.close()
        cb.close()


def test_ram_lru_prompt_cache_prefix_hit_all_three_families():
    from mlx_lm.server import LRUPromptCache
    from horizonkv.gqa_cache import HorizonGQACache
    from horizonkv.mla import HorizonMLACache
    from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache

    lru = LRUPromptCache()
    gqa = HorizonGQACache(n_q=4, n_kv=2, head_dim=32, hot_window=8, sink=2, k_ep=4, disk_dir=None, box_block_size=4)
    q = mx.random.normal((4, 32, 32))
    k = mx.random.normal((2, 32, 32))
    v = mx.random.normal((2, 32, 32))
    gqa.layer_state.forward_chunk(q, k, q, k, v, query_l4=False)

    mla = HorizonMLACache(kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=8, disk_path=None, box_block_size=4)
    mla.update(mx.random.normal((1, 1, 40, 16)), mx.random.normal((1, 1, 40, 8)))

    q4 = HorizonQwen4LayerCache(n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, disk_path=None, hot_window=8)
    q4.append_blocks(mx.ones((1, 2, 16, 16)), mx.ones((1, 2, 16, 16)), mx.ones((1, 4, 8)))
    q4.offset = 16

    for key_id, cache_list in (("gqa", [gqa]), ("mla", [mla]), ("q4", [q4])):
        lru.insert_cache(key_id, [1, 2, 3, 4], cache_list)
        fetched, rest = lru.fetch_nearest_cache(key_id, [1, 2, 3, 4, 5])
        assert fetched is not None and rest == [5]
        assert fetched[0].offset == cache_list[0].offset

