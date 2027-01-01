"""HorizonKV v0.4.0 Pillar 4 tests:
  - Qwen3.5 / Qwen3-Next gated-query GQA detection & bit-exact parity (partial RoPE + gate)
  - Self-contained atomic persistent GQA & hybrid (ArraysCache + HorizonGQACache) sessions
  - Plaintext + AES-256-GCM AEAD encryption, tamper fail-closed, anti-downgrade, gen_<id> atomic replace
  - Pinned-FD open-reader re-export & read-only base + private delta overlay
  - 4 KiB NVMe sector alignment (`sector_align=True`)
  - L4 I/O telemetry in `cache_stats()` & Zig native status in `hkv info`
"""
from __future__ import annotations

import copy
import json
import types
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

pytest.importorskip("mlx", reason="Apple Silicon MLX backend not available on this platform")
import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402


def _make_fake_qwen3_next_attn(
    hidden_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    head_dim: int = 32,
    partial_rotary_factor: float = 0.25,
):
    """Instantiate real `mlx_lm.models.qwen3_next.layers.Qwen3NextAttention` with tiny dims."""
    q3n = pytest.importorskip("mlx_lm.models.qwen3_next.layers")
    args = types.SimpleNamespace(
        hidden_size=hidden_size,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        head_dim=head_dim,
        rms_norm_eps=1e-6,
        partial_rotary_factor=partial_rotary_factor,
        rope_theta=1000000.0,
        rope_parameters={"rope_theta": 1000000.0, "partial_rotary_factor": partial_rotary_factor},
        rope_scaling=None,
        attention_bias=False,
        max_position_embeddings=32768,
    )
    attn = q3n.Qwen3NextAttention(args)
    mx.eval(attn.parameters())
    return attn


def test_qwen35_gated_detection_accepts_known_and_rejects_unknown():
    from horizonkv.gqa_cache import (
        is_qwen3_5_gated_gqa_attention,
        is_standard_gqa_attention,
        is_supported_gqa_attention,
    )

    q3n_attn = _make_fake_qwen3_next_attn()
    # Strict standard check stays False; explicit Qwen3.5 gated check & supported check return True!
    assert is_standard_gqa_attention(q3n_attn) is False
    assert is_qwen3_5_gated_gqa_attention(q3n_attn) is True
    assert is_supported_gqa_attention(q3n_attn) is True

    # Unknown custom gated attention MUST STILL be rejected by ALL checks!
    class _MysteryGatedAttn(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.n_heads = 4
            self.n_kv_heads = 2
            self.head_dim = 32
            self.scale = 32 ** -0.5
            self.q_proj = nn.Linear(64, 2 * 4 * 32, bias=False)
            self.k_proj = nn.Linear(64, 2 * 32, bias=False)
            self.v_proj = nn.Linear(64, 2 * 32, bias=False)
            self.o_proj = nn.Linear(4 * 32, 64, bias=False)
            self.rope = nn.RoPE(16)

    mystery = _MysteryGatedAttn()
    assert is_standard_gqa_attention(mystery) is False
    assert is_qwen3_5_gated_gqa_attention(mystery) is False
    assert is_supported_gqa_attention(mystery) is False


def test_qwen35_gated_attention_exact_parity_prefill_and_decode(tmp_path: Path):
    """Stock `Qwen3NextAttention` vs `HorizonGQAAttention` match bit-close on prefill + decode with partial RoPE."""
    from mlx_lm.models.cache import KVCache
    from horizonkv.gqa_cache import HorizonGQAAttention, HorizonGQACache, extract_layer_inv_freq

    mx.random.seed(7)
    attn_stock = _make_fake_qwen3_next_attn(
        hidden_size=128, num_heads=4, num_kv_heads=2, head_dim=32, partial_rotary_factor=0.25
    )
    # Verify partial RoPE inv_freq extraction produces rope_dim/2 = 4 frequencies (NOT head_dim/2 = 16!)
    inv_freq = extract_layer_inv_freq(attn_stock, 32)
    assert inv_freq is not None
    assert inv_freq.shape == (4,)

    wrapped = HorizonGQAAttention(attn_stock)
    stock_cache = KVCache()
    hkv_cache = HorizonGQACache(
        n_q=4,
        n_kv=2,
        head_dim=32,
        layer_idx=0,
        hot_window=64,
        sink=4,
        k_ep=16,
        disk_dir=tmp_path / "l4",
        inv_freq=inv_freq,
        state_dtype=mx.float32,
    )
    try:
        x_prefill = mx.random.normal((1, 20, 128)).astype(mx.bfloat16)
        y_stock = attn_stock(x_prefill, mask="causal", cache=stock_cache)
        y_hkv = wrapped(x_prefill, mask="causal", cache=hkv_cache)
        mx.eval(y_stock, y_hkv)
        diff_prefill = float(mx.max(mx.abs(y_stock.astype(mx.float32) - y_hkv.astype(mx.float32))).item())
        assert diff_prefill < 5e-3, f"Prefill mismatch on Qwen3NextAttention: {diff_prefill}"

        # Multi-step autoregressive decode inside hot window -> exact bfloat16 match with stock KVCache!
        for step in range(8):
            x_tok = mx.random.normal((1, 1, 128)).astype(mx.bfloat16)
            ys = attn_stock(x_tok, mask=None, cache=stock_cache)
            yh = wrapped(x_tok, mask=None, cache=hkv_cache)
            mx.eval(ys, yh)
            diff_dec = float(mx.max(mx.abs(ys.astype(mx.float32) - yh.astype(mx.float32))).item())
            assert diff_dec < 5e-3, f"Decode step {step} mismatch on Qwen3NextAttention: {diff_dec}"

        # Now push past hot_window=64 to exercise partial-RoPE `_inverse_rope` & L4 eviction cleanly!
        x_long = mx.random.normal((1, 96, 128)).astype(mx.bfloat16)
        y_long = wrapped(x_long, mask="causal", cache=hkv_cache)
        mx.eval(y_long)
        assert y_long.shape == (1, 96, 128)
        assert mx.all(mx.isfinite(y_long)).item()
        assert any(a is not None and a.n_tok > 0 for a in hkv_cache.layer_state.l4_archives)
    finally:
        hkv_cache.close()


@pytest.mark.parametrize("encrypt", [False, True])
@pytest.mark.parametrize("sector_align", [False, True])
def test_gqa_hybrid_save_load_atomic_delta_sector_align_and_telemetry(
    tmp_path: Path, encrypt: bool, sector_align: bool
):
    """End-to-end test of `horizonkv.save_session` / `load_session` on hybrid ArraysCache + HorizonGQACache."""
    from mlx_lm.models.cache import ArraysCache
    import horizonkv
    from horizonkv.gqa_cache import HorizonGQACache

    key = b"K" * 32 if encrypt else None
    mx.random.seed(123)

    # Build a 2-layer hybrid session: Layer 0 = ArraysCache (Qwen3.5 DeltaNet), Layer 1 = HorizonGQACache
    ac = ArraysCache(2)
    ac.cache[0] = mx.random.normal((1, 4, 16)).astype(mx.bfloat16)
    ac.cache[1] = mx.random.normal((1, 2, 16, 16)).astype(mx.float32)
    mx.eval(ac.cache[0], ac.cache[1])

    gqa = HorizonGQACache(
        n_q=4,
        n_kv=2,
        head_dim=32,
        layer_idx=1,
        hot_window=16,
        sink=4,
        k_ep=8,
        disk_dir=tmp_path / "live_l4",
        box_block_size=8,
        sector_align=sector_align,
        encrypt_l4=encrypt,
        encryption_key=key,
        refresh_interval=4,
        state_dtype=mx.float32,
    )
    loaded = None
    try:
        # Push 96 tokens -> triggers L1 eviction -> L2 -> L4 NVMe cold blocks!
        q = mx.random.normal((4, 96, 32)).astype(mx.float32)
        k = mx.random.normal((2, 96, 32)).astype(mx.float32)
        v = mx.random.normal((2, 96, 32)).astype(mx.float32)
        gqa.layer_state.forward_chunk(q, k, q, k, v, query_l4=False)
        # Run 2 decode steps to populate _l4_cache and L4 I/O telemetry
        for _ in range(2):
            qd = mx.random.normal((4, 1, 32)).astype(mx.float32)
            kd = mx.random.normal((2, 1, 32)).astype(mx.float32)
            vd = mx.random.normal((2, 1, 32)).astype(mx.float32)
            gqa.layer_state.forward_chunk(qd, kd, qd, kd, vd, query_l4=True)

        stats = horizonkv.cache_stats([ac, gqa])
        assert stats["n_horizon_layers"] == 1
        assert stats["l4_blocks_read"] > 0
        assert stats["l4_read_bytes"] > 0
        assert stats["l4_read_ms"] >= 0.0

        # Verify 4 KiB sector alignment on disk!
        for arch in gqa.layer_state.l4_archives:
            assert arch is not None and arch._n_blocks > 0
            if sector_align:
                assert arch._disk_blk_bytes % 4096 == 0
                assert arch._blk_file.stat().st_size % 4096 == 0

        sdir = tmp_path / "saved_hybrid_sess"
        horizonkv.save_session([ac, gqa], sdir, encryption_key=key)

        if sector_align:
            for blk_p in sdir.glob("*.blk"):
                assert blk_p.stat().st_size % 4096 == 0

        # Anti-downgrade / missing key checks when encrypted
        if encrypt:
            from horizonkv.crypto import L4IntegrityError

            with pytest.raises(L4IntegrityError):
                horizonkv.load_session(sdir)
            with pytest.raises(L4IntegrityError):
                horizonkv.load_session(sdir, encryption_key=b"W" * 32)
        else:
            from horizonkv.crypto import L4IntegrityError

            with pytest.raises(L4IntegrityError):
                horizonkv.load_session(sdir, require_encryption=True)

        loaded = horizonkv.load_session(sdir, encryption_key=key)
        assert len(loaded) == 2
        assert isinstance(loaded[0], ArraysCache)
        assert isinstance(loaded[1], HorizonGQACache)
        assert loaded[1].offset == gqa.offset
        # Exact lossless ArraysCache restoration
        assert float(mx.max(mx.abs(loaded[0].cache[0].astype(mx.float32) - ac.cache[0].astype(mx.float32))).item()) == 0.0
        assert float(mx.max(mx.abs(loaded[0].cache[1] - ac.cache[1])).item()) == 0.0

        # Exact bit-close continuation parity between live `gqa` and cold-resumed `loaded[1]` across 6 steps (including L4 refresh!)
        for step in range(6):
            q_next = mx.random.normal((4, 1, 32)).astype(mx.float32)
            k_next = mx.random.normal((2, 1, 32)).astype(mx.float32)
            v_next = mx.random.normal((2, 1, 32)).astype(mx.float32)
            y_live = gqa.layer_state.forward_chunk(q_next, k_next, q_next, k_next, v_next, query_l4=True)
            y_res = loaded[1].layer_state.forward_chunk(q_next, k_next, q_next, k_next, v_next, query_l4=True)
            mx.eval(y_live, y_res)
            diff = float(mx.max(mx.abs(y_live - y_res)).item())
            assert diff < 1e-5, f"Resume continuation mismatch at step {step} (enc={encrypt}, align={sector_align}): {diff}"

        # Appending 64 more tokens to resumed reader routes to private delta overlay WITHOUT mutating saved checkpoint!
        base_sizes = {p.name: p.stat().st_size for p in sdir.glob("*.blk")}
        q_ext = mx.random.normal((4, 64, 32)).astype(mx.float32)
        k_ext = mx.random.normal((2, 64, 32)).astype(mx.float32)
        v_ext = mx.random.normal((2, 64, 32)).astype(mx.float32)
        loaded[1].layer_state.forward_chunk(q_ext, k_ext, q_ext, k_ext, v_ext, query_l4=False)
        for p in sdir.glob("*.blk"):
            assert p.stat().st_size == base_sizes[p.name], "Read-only checkpoint mutated by resumed reader!"
        assert loaded[1].layer_state.l4_archives[0]._delta_blk_fd >= 0
    finally:
        gqa.close()
        if loaded is not None:
            for c in loaded:
                if hasattr(c, "close"):
                    c.close()


def test_gqa_atomic_replacement_pinned_fd_reexport_and_tamper_rejection(tmp_path: Path):
    """Verify:
      1. Interrupted overwrite NEVER mixes two GQA sessions (gen_<id> atomic replacement).
      2. Open reader of A re-exported to C after dir replaced with B still exports A (pinned FDs).
      3. Skewed layer offsets rejected on save & tampered meta rejected on load.
      4. Flipping a single byte in encrypted .blk triggers L4IntegrityError fail-closed.
    """
    from horizonkv.crypto import L4IntegrityError
    from horizonkv.gqa_cache import HorizonGQACache, load_gqa_session, save_gqa_session

    def _make_const_gqa(val: float, ddir: Path) -> HorizonGQACache:
        c = HorizonGQACache(
            n_q=2, n_kv=1, head_dim=16, layer_idx=0, hot_window=8, sink=2, k_ep=4,
            disk_dir=ddir, box_block_size=8, state_dtype=mx.float32,
        )
        T = 64
        c.layer_state.forward_chunk(
            mx.full((2, T, 16), val), mx.full((1, T, 16), val),
            mx.full((2, T, 16), val), mx.full((1, T, 16), val), mx.full((1, T, 16), val),
            query_l4=False,
        )
        return c

    sdir = tmp_path / "atomic_gqa"
    a = _make_const_gqa(1.0, tmp_path / "live_a")
    b = _make_const_gqa(7.0, tmp_path / "live_b")
    try:
        save_gqa_session([a], sdir)

        # 1. Interrupted overwrite after exporting cold blocks -> old generation MUST survive intact!
        real_atomic = __import__("horizonkv.gqa_cache", fromlist=["_atomic_write_bytes"])._atomic_write_bytes
        calls = {"n": 0}

        def _boom_on_hot(path: Path, data: bytes) -> None:
            calls["n"] += 1
            if "hot_state" in path.name:
                raise OSError("simulated power loss before hot_state")
            real_atomic(path, data)

        with patch("horizonkv.gqa_cache._atomic_write_bytes", side_effect=_boom_on_hot):
            with pytest.raises(OSError, match="simulated power loss"):
                save_gqa_session([b], sdir)

        check_a = load_gqa_session(sdir)
        try:
            arch = check_a[0].layer_state.l4_archives[0]
            blk_raw, _ = arch._pread_blk_range_plain(0, 1)
            rec = np.frombuffer(blk_raw, dtype=arch._blk_dtype)
            v0 = rec["v"][0].astype(np.float32) * rec["vs"][0][:, None].astype(np.float32)
            assert float(np.mean(v0)) == pytest.approx(1.0, abs=0.1)
            assert float(mx.mean(check_a[0].layer_state.ring_v).item()) == pytest.approx(1.0, abs=0.05)

            # 2. Replace `sdir` cleanly with B while `check_a` stays open, then re-export `check_a` to C!
            save_gqa_session([b], sdir)
            c_dir = tmp_path / "reexported_c"
            save_gqa_session(check_a, c_dir)
            check_c = load_gqa_session(c_dir)
            try:
                arch_c = check_c[0].layer_state.l4_archives[0]
                blk_c, _ = arch_c._pread_blk_range_plain(0, 1)
                rec_c = np.frombuffer(blk_c, dtype=arch_c._blk_dtype)
                vc = rec_c["v"][0].astype(np.float32) * rec_c["vs"][0][:, None].astype(np.float32)
                assert float(np.mean(vc)) == pytest.approx(1.0, abs=0.1), "Open reader leaked B into C!"
                assert float(mx.mean(check_c[0].layer_state.ring_v).item()) == pytest.approx(1.0, abs=0.05)
            finally:
                for x in check_c:
                    x.close()
        finally:
            for x in check_a:
                x.close()

        # 3. Skewed layer offsets rejected on save & tampered meta rejected on load
        b_short = HorizonGQACache(
            n_q=2, n_kv=1, head_dim=16, layer_idx=1, hot_window=8, sink=2, k_ep=4,
            disk_dir=tmp_path / "live_short", box_block_size=8, state_dtype=mx.float32,
        )
        try:
            b_short.layer_state.forward_chunk(
                mx.ones((2, 16, 16)), mx.ones((1, 16, 16)),
                mx.ones((2, 16, 16)), mx.ones((1, 16, 16)), mx.ones((1, 16, 16)),
                query_l4=False,
            )
            with pytest.raises(ValueError, match="skewed"):
                save_gqa_session([a, b_short], tmp_path / "skew_out")
        finally:
            b_short.close()

        # 4. Encrypted tamper fail-closed on a flipped ciphertext byte (both block 0 AND last block!)
        enc_dir = tmp_path / "enc_tamper"
        key = b"Z" * 32
        save_gqa_session([a], enc_dir, encryption_key=key)
        blk_file = next(enc_dir.glob("*.blk"))
        raw = bytearray(blk_file.read_bytes())
        raw[0] ^= 0xFF
        raw[-1] ^= 0xFF
        blk_file.write_bytes(bytes(raw))
        loaded_enc = load_gqa_session(enc_dir, encryption_key=key)
        try:
            arch_e = loaded_enc[0].layer_state.l4_archives[0]
            with pytest.raises(L4IntegrityError):
                arch_e._pread_blk_range_plain(0, 1)
            with pytest.raises(L4IntegrityError):
                arch_e._pread_blk_range_plain(arch_e._n_blocks - 1, 1)
        finally:
            for x in loaded_enc:
                x.close()
    finally:
        a.close()
        b.close()


def test_hkv_info_reports_zig_native_and_qwen35_adapter():
    from horizonkv.cli import format_info

    txt = format_info()
    assert "Native Core" in txt
    assert "MLX Hybrid Gated" in txt
    assert "Qwen3.5" in txt
