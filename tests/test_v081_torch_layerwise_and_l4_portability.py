"""Tests for HorizonKV v0.8.1:
  - Zero-drift PyTorch layerwise Flash L4 prefill (`prefill_torch_mla_layerwise_l4`)
    for both DeepseekV3ForCausalLM ((cos, sin) RoPE) and DeepseekV2ForCausalLM
    (q_lora_rank=None + complex freqs_cis RoPE, Issue #31), covering both fast SDPA
    and strictly VRAM-bounded online-softmax tiled KV paths plus cold session resume.
  - Cross-platform Windows portability for `palimpsest/mlx_x0/l4_archive.py`
    (Issue #42): clean import without mlx/fcntl/resource, O_BINARY, and thread-safe
    Windows positional pread/pwrite fallback across `.blk`/`.box`/`.mbox` + AEAD.
"""

from __future__ import annotations

import math
import os
import subprocess
import sys
import threading
from pathlib import Path

import numpy as np
import pytest


def _make_v3_model(layers: int = 2, seed: int = 811):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg = transformers.DeepseekV3Config(
        vocab_size=256,
        hidden_size=96,
        intermediate_size=192,
        moe_intermediate_size=96,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=64,
        kv_lora_rank=48,
        qk_nope_head_dim=24,
        qk_rope_head_dim=16,
        v_head_dim=24,
        first_k_dense_replace=layers,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        max_position_embeddings=1024,
        rope_interleave=True,
        _attn_implementation="eager",
    )
    torch.manual_seed(seed)
    return transformers.DeepseekV3ForCausalLM(cfg).eval()


def _make_v2_lite_model(layers: int = 2, seed: int = 812):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    cfg_cls = getattr(transformers, "DeepseekV2Config", None)
    mdl_cls = getattr(transformers, "DeepseekV2ForCausalLM", None)
    if cfg_cls is None or mdl_cls is None:
        pytest.skip("DeepseekV2ForCausalLM not present in installed transformers")
    cfg = cfg_cls(
        vocab_size=256,
        hidden_size=96,
        intermediate_size=192,
        moe_intermediate_size=96,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=4,
        q_lora_rank=None,  # Matches DeepSeek-V2-Lite!
        kv_lora_rank=48,
        qk_nope_head_dim=24,
        qk_rope_head_dim=16,
        v_head_dim=24,
        first_k_dense_replace=layers,
        n_routed_experts=4,
        num_experts_per_tok=2,
        n_group=2,
        topk_group=1,
        max_position_embeddings=1024,
        _attn_implementation="eager",
    )
    torch.manual_seed(seed)
    return mdl_cls(cfg).eval()


@pytest.mark.parametrize("kv_budget_mib", [256.0, 0.0])
def test_prefill_torch_mla_layerwise_v3_exact_parity_and_cold_resume(
    tmp_path: Path, kv_budget_mib: float
) -> None:
    torch = pytest.importorskip("torch")
    from horizonkv.torch_mla import (
        TorchHorizonMLASession,
        prefill_torch_mla_layerwise_l4,
        wrap_hf_deepseek_mla,
    )

    model = _make_v3_model(layers=2, seed=811)
    T = 192
    torch.manual_seed(911)
    ids = torch.randint(0, 256, (1, T + 1), dtype=torch.long)
    prompt = ids[:, :T]
    next_tok = ids[:, T : T + 1]

    with torch.no_grad():
        ref_full = model(prompt, use_cache=False).logits  # (1, T, vocab)

    sess_dir = tmp_path / f"v3_lw_{int(kv_budget_mib)}"
    sess = wrap_hf_deepseek_mla(
        model,
        session_dir=sess_dir,
        sink=8,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        box_block_size=16,
        box_top_blocks=4,
        top_tokens=32,
        refresh_interval=4,
        async_prefetch=False,
        cold_quant="wht4",
        value_residual=True,
    )
    try:
        # Full-sequence logits parity
        lw_logits = prefill_torch_mla_layerwise_l4(
            model,
            prompt,
            sess,
            chunk_q=48,
            kv_expand_budget_mib=kv_budget_mib,
            kv_chunk=64,
            return_last_only=False,
        )
        assert lw_logits.shape == ref_full.shape
        max_diff = float((lw_logits - ref_full).abs().max().item())
        assert max_diff < 1e-4, f"Layerwise V3 prefill drift too high (budget={kv_budget_mib}): {max_diff}"

        # Zero cold L4 refreshes during prefill, and all T tokens archived cleanly!
        assert sess.offset == T
        assert sess[0].n_cold == T - 8 - 32
        assert sess.stats()["refresh_count"] == 0

        # Save & cold-resume next decode token must match live decode exactly
        sess.save_session(sess_dir)
        with torch.no_grad():
            live_next = model(next_tok, cache=sess, use_cache=True).logits[0, -1].clone()

        reloaded = TorchHorizonMLASession.load_session(
            sess_dir, device="cpu", dtype=torch.float32, async_prefetch=False
        )
        try:
            with torch.no_grad():
                rel_next = model(next_tok, cache=reloaded, use_cache=True).logits[0, -1].clone()
            res_diff = float((live_next - rel_next).abs().max().item())
            assert res_diff < 1e-5, f"Cold resume mismatch after layerwise prefill: {res_diff}"
        finally:
            reloaded.close()
    finally:
        sess.close()


@pytest.mark.parametrize("kv_budget_mib", [256.0, 0.0])
def test_prefill_torch_mla_layerwise_v2_lite_complex_rope_parity(
    tmp_path: Path, kv_budget_mib: float
) -> None:
    torch = pytest.importorskip("torch")
    from horizonkv.torch_mla import prefill_torch_mla_layerwise_l4, wrap_hf_deepseek_mla

    model = _make_v2_lite_model(layers=2, seed=812)
    T = 160
    torch.manual_seed(912)
    prompt = torch.randint(0, 256, (1, T), dtype=torch.long)

    with torch.no_grad():
        ref_last = model(prompt, use_cache=False).logits[:, -1:, :]

    sess = wrap_hf_deepseek_mla(
        model,
        disk_dir=tmp_path / f"v2_lw_{int(kv_budget_mib)}",
        sink=8,
        hot_window=32,
        device="cpu",
        dtype=torch.float32,
        box_block_size=16,
        refresh_interval=8,
        async_prefetch=False,
    )
    try:
        lw_last = prefill_torch_mla_layerwise_l4(
            model,
            prompt,
            sess,
            chunk_q=64,
            kv_expand_budget_mib=kv_budget_mib,
            kv_chunk=64,
            return_last_only=True,
        )
        assert lw_last.shape == ref_last.shape
        max_diff = float((lw_last - ref_last).abs().max().item())
        assert max_diff < 1e-4, f"Layerwise V2-Lite prefill drift too high (budget={kv_budget_mib}): {max_diff}"
        assert sess.offset == T
        assert sess[0].n_cold == T - 8 - 32
        assert sess.stats()["refresh_count"] == 0

        # Non-empty session must be rejected cleanly
        with pytest.raises(ValueError, match="fresh empty session"):
            prefill_torch_mla_layerwise_l4(model, prompt[:, :4], sess)
    finally:
        sess.close()


def test_l4_archive_imports_cleanly_without_mlx_fcntl_resource() -> None:
    """Verify `palimpsest.mlx_x0.l4_archive` (including disk .mbox) imports and runs without mlx/fcntl/resource."""
    repo_root = Path(__file__).resolve().parent.parent
    code = r"""
import sys, tempfile, math
from pathlib import Path
import numpy as np

for mod in ("mlx", "mlx.core", "fcntl", "resource"):
    sys.modules[mod] = None

from palimpsest.mlx_x0.l4_archive import GroupL4Archive

rng = np.random.default_rng(813)
D, B, N = 64, 16, 128
kf = rng.normal(0.0, 0.7, size=(N, D)).astype(np.float32)
vf = rng.normal(0.0, 0.7, size=(N, D)).astype(np.float32)
ks = np.clip(np.abs(kf).max(axis=-1) / 127.0, 1e-4, 65504.0).astype(np.float16)
vs = np.clip(np.abs(vf).max(axis=-1) / 127.0, 1e-4, 65504.0).astype(np.float16)
ki = np.clip(np.round(kf / ks.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
vi = np.clip(np.round(vf / vs.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
pos = np.arange(N, dtype=np.int32)

with tempfile.TemporaryDirectory() as td:
    arch = GroupL4Archive(d_h=D, disk_path=Path(td) / "g0", box_block_size=B, enable_moment_residual=True, cold_quant="wht4")
    try:
        arch.append_evicted(ki, vi, ks, vs, pos)
        assert arch._mbox_on_disk and arch._moment_n_blocks == N // B
        assert arch.host_bytes() < 4096
        q = rng.normal(0.0, 0.5, size=(2, 1, D)).astype(np.float32)
        res = arch.compute_pruned_tail_residual_gibbs(q, np.arange(0, 16, dtype=np.int32), dedupe_cut=128, attn_scale=1.0 / math.sqrt(D))
        assert res is not None and all(np.all(np.isfinite(x)) for x in res)
    finally:
        arch.close()
print("NON_MLX_POSIX_FREE_MBOX_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        check=True,
    )
    assert "NON_MLX_POSIX_FREE_MBOX_OK" in proc.stdout


def test_l4_archive_windows_pwrite_pread_fallback_concurrent_and_aead(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Exercise GroupL4Archive `.blk`/`.box`/`.mbox` on the Windows no-pread/no-pwrite I/O path."""
    from horizonkv.crypto import L4IntegrityError, generate_l4_key
    import palimpsest.mlx_x0.l4_archive as l4m

    monkeypatch.delattr(os, "pwrite", raising=False)
    monkeypatch.delattr(os, "pread", raising=False)

    rng = np.random.default_rng(814)
    D, B, N = 96, 16, 256
    scale = 1.0 / math.sqrt(float(D))
    kf = rng.normal(0.0, 0.8, size=(N, D)).astype(np.float32)
    vf = rng.normal(0.0, 0.8, size=(N, D)).astype(np.float32)
    ks = np.clip(np.abs(kf).max(axis=-1) / 127.0, 1e-4, 65504.0).astype(np.float16)
    vs = np.clip(np.abs(vf).max(axis=-1) / 127.0, 1e-4, 65504.0).astype(np.float16)
    ki = np.clip(np.round(kf / ks.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    vi = np.clip(np.round(vf / vs.astype(np.float32)[:, None]), -127, 127).astype(np.int8)
    pos = np.arange(N, dtype=np.int32)

    key = generate_l4_key()
    arch_ram = l4m.GroupL4Archive(
        d_h=D, disk_path=None, box_block_size=B, enable_moment_residual=True, cold_quant="wht4"
    )
    arch_win = l4m.GroupL4Archive(
        d_h=D,
        disk_path=tmp_path / "win_grp0",
        box_block_size=B,
        enable_moment_residual=True,
        cold_quant="wht4",
        encrypt_l4=True,
        encryption_key=key,
        unlink_on_close=False,
    )
    try:
        # Append in identical 64-token chunks and flush RAM moment boxes per chunk so both
        # RAM and disk archives freeze identical _m_mu_k/_m_mu_v on the first 64-token flush.
        for s0 in range(0, N, 64):
            arch_ram.append_evicted(ki[s0 : s0 + 64], vi[s0 : s0 + 64], ks[s0 : s0 + 64], vs[s0 : s0 + 64], pos[s0 : s0 + 64])
            arch_ram._ensure_ram_moment_boxes()
            arch_win.append_evicted(ki[s0 : s0 + 64], vi[s0 : s0 + 64], ks[s0 : s0 + 64], vs[s0 : s0 + 64], pos[s0 : s0 + 64])

        assert arch_win._moment_n_blocks == N // B
        q_mat = rng.normal(0.0, 0.5, size=(4, 1, D)).astype(np.float32)
        excl = np.arange(16, 48, dtype=np.int32)
        ref = arch_ram.compute_pruned_tail_residual_gibbs(q_mat, excl, dedupe_cut=240, attn_scale=scale)
        assert ref is not None

        # 8 concurrent threads reading encrypted .mbox via Windows independent-handle _pread_all
        errors: list[Exception] = []

        def _reader() -> None:
            try:
                for _ in range(4):
                    got = arch_win.compute_pruned_tail_residual_gibbs(
                        q_mat, excl, dedupe_cut=240, attn_scale=scale
                    )
                    assert got is not None
                    for a, b in zip(got, ref):
                        np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-5)
            except Exception as exc:
                errors.append(exc)

        threads = [threading.Thread(target=_reader) for _ in range(8)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert not errors, f"Concurrent Windows .mbox reads failed: {errors}"

        # Tamper encrypted .mbox and verify L4IntegrityError via Windows _pread_all
        mbox_path = arch_win._mbox_file
        assert mbox_path is not None and mbox_path.exists()
        raw_b = bytearray(mbox_path.read_bytes())
        raw_b[-1] ^= 0xFF
        mbox_path.write_bytes(bytes(raw_b))
        with pytest.raises(L4IntegrityError):
            arch_win.compute_pruned_tail_residual_gibbs(q_mat, excl, dedupe_cut=240, attn_scale=scale)
    finally:
        arch_ram.close()
        arch_win.close()

    # Verify Windows write handle cache cleaned up completely on close()
    assert len(l4m._WIN_WRITE_FD_CACHE) == 0
