"""Tests for Issue #27: cross-engine handoff validation and model_fingerprint enforcement.

Covers:
  - Canonical `compute_model_fingerprint`, `model_fingerprint_bytes32`, tamper detection.
  - `TorchHorizonMLACache` & `TorchHorizonMLASession`: save/load with `model_fingerprint`,
    refusal by name BEFORE touching payload files on mismatch, missing fingerprint, or tampering.
  - MLX Qwen4 (`save_qwen4_session` / `load_qwen4_session`), GQA, MLA, Delta-Softmax, and
    `horizonkv.save_session` / `load_session` `model_fingerprint` round-trip and refusal.
  - `validate_session_handoff`: valid Torch MLA & Qwen4 sessions, plus refusal on truncated
    payload files, path traversal, schema mismatch, skewed offsets, unknown format_version,
    and model_fingerprint mismatch.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from horizonkv.handoff import (
    compute_layer_schema_hash,
    compute_model_fingerprint,
    model_fingerprint_bytes32,
    require_session_model_fingerprint,
    validate_session_handoff,
)


def test_compute_model_fingerprint_canonical_and_tamper_detection() -> None:
    fp1 = compute_model_fingerprint(
        {"arch": "qwen4_moe", "num_layers": 40, "rope_theta": 1000000.0, "kv_quant": "int8"}
    )
    fp2 = compute_model_fingerprint(
        {"kv_quant": "int8", "rope_theta": 1000000.0, "num_layers": 40, "arch": "qwen4_moe"}
    )
    assert fp1["sha256"] == fp2["sha256"]
    assert len(fp1["sha256"]) == 64
    assert model_fingerprint_bytes32(fp1) == bytes.fromhex(fp1["sha256"])

    # Raw sha256 string or sha256:<hex> preserves digest without re-hashing
    assert compute_model_fingerprint(fp1["sha256"])["sha256"] == fp1["sha256"]
    assert compute_model_fingerprint(f"sha256:{fp1['sha256'].upper()}")["sha256"] == fp1["sha256"]

    # Model object extraction
    fake_model = SimpleNamespace(
        config=SimpleNamespace(
            model_type="deepseek_v3",
            _name_or_path="example/deepseek-v3-tiny",
            num_hidden_layers=4,
            kv_lora_rank=64,
            qk_rope_head_dim=16,
            rope_theta=10000.0,
        )
    )
    mfp = compute_model_fingerprint(fake_model, extra={"kv_quant": "int8"})
    assert mfp["arch"] == "deepseek_v3"
    assert mfp["kv_quant"] == "int8"
    assert len(mfp["sha256"]) == 64

    # Tampered embedded sha256 fails closed
    tampered = dict(fp1)
    tampered["num_layers"] = 48
    with pytest.raises(ValueError, match="integrity mismatch"):
        compute_model_fingerprint(tampered)

    # Reject bool/int types
    with pytest.raises(TypeError):
        compute_model_fingerprint(True)  # type: ignore[arg-type]


def test_require_session_model_fingerprint_refusals(tmp_path: Path) -> None:
    fp_a = compute_model_fingerprint({"arch": "qwen4_moe", "weights": "rev-a"})
    fp_b = compute_model_fingerprint({"arch": "qwen4_moe", "weights": "rev-b"})

    # Missing fingerprint refused when expected is supplied
    with pytest.raises(ValueError, match="missing model_fingerprint"):
        require_session_model_fingerprint({}, tmp_path, fp_a)

    # Mismatch refused by name
    with pytest.raises(ValueError, match="model_fingerprint mismatch"):
        require_session_model_fingerprint(
            {"model_fingerprint": fp_a, "model_hash": fp_a["sha256"]},
            tmp_path,
            fp_b,
        )

    # Disagreement between model_hash and model_fingerprint.sha256 refused even without expected
    with pytest.raises(ValueError, match="disagrees"):
        require_session_model_fingerprint(
            {"model_fingerprint": fp_a, "model_hash": fp_b["sha256"]},
            tmp_path,
            None,
        )


def test_torch_mla_single_and_multi_model_fingerprint_before_payload(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from horizonkv.torch_mla import TorchHorizonMLACache, TorchHorizonMLASession

    fp_good = compute_model_fingerprint(
        {"arch": "deepseek_v3", "kv_lora_rank": 16, "qk_rope_head_dim": 8, "rev": "v1"}
    )
    fp_wrong = compute_model_fingerprint(
        {"arch": "deepseek_v3", "kv_lora_rank": 16, "qk_rope_head_dim": 8, "rev": "v2"}
    )

    # --- Single-layer ---
    sdir1 = tmp_path / "single"
    c = TorchHorizonMLACache(
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        sink=4,
        hot_window=8,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "live_l0",
        box_block_size=8,
        sbox_size=4,
    )
    c.update(torch.randn((44, 16)), torch.randn((44, 8)))
    c.save_session(sdir1, model_fingerprint=fp_good)
    c.close()

    # Validate handoff report
    rep = validate_session_handoff(
        sdir1,
        expected_family="torch_mla",
        expected_model_fingerprint=fp_good,
        expected_layer_schema={"kv_lora_rank": 16, "qk_rope_head_dim": 8, "num_layers": 1},
    )
    assert rep["valid"] is True
    assert rep["model_hash"] == fp_good["sha256"]
    assert rep["offset"] == 44

    # Matching load works (both dict and raw sha256 string)
    r1 = TorchHorizonMLACache.load_session(sdir1, expected_model_fingerprint=fp_good["sha256"])
    assert r1.offset == 44
    r1.close()

    # Delete payload files to prove refusal happens BEFORE touching payload!
    meta1 = json.loads((sdir1 / "session_meta.json").read_text())
    (sdir1 / meta1["hot_state_file"]).unlink()
    with pytest.raises(ValueError, match="model_fingerprint mismatch"):
        TorchHorizonMLACache.load_session(sdir1, expected_model_fingerprint=fp_wrong)

    # Tampered model_fingerprint rejected even when expected_model_fingerprint=None
    meta1["model_fingerprint"]["rev"] = "tampered"
    (sdir1 / "session_meta.json").write_text(json.dumps(meta1))
    with pytest.raises(ValueError, match="invalid model_fingerprint"):
        TorchHorizonMLACache.load_session(sdir1)

    # --- Multi-layer ---
    sdir2 = tmp_path / "multi"
    sess = TorchHorizonMLASession(
        num_layers=2,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        sink=4,
        hot_window=8,
        device="cpu",
        dtype=torch.float32,
        disk_dir=tmp_path / "live_multi",
        box_block_size=8,
        sbox_size=4,
    )
    for lyr in sess.layers:
        lyr.update(torch.randn((44, 16)), torch.randn((44, 8)))
    sess.save_session(sdir2, model_fingerprint=fp_good)
    sess.close()

    rep2 = validate_session_handoff(
        sdir2,
        expected_family="torch_mla",
        expected_model_fingerprint=fp_good,
        expected_layer_schema={"num_layers": 2, "kv_lora_rank": 16},
    )
    assert rep2["num_layers"] == 2
    assert rep2["files_checked"] >= 5

    r2 = TorchHorizonMLASession.load_session(sdir2, expected_model_fingerprint=fp_good)
    assert r2.offset == 44
    r2.close()

    # Truncate a cold .blk file and confirm validate_session_handoff catches it
    meta2 = json.loads((sdir2 / "session_meta.json").read_text())
    blk_path = sdir2 / meta2["layers"][0]["blk_file"]
    blk_path.write_bytes(blk_path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="size mismatch"):
        validate_session_handoff(sdir2, expected_model_fingerprint=fp_good)

    # Delete hot_state and confirm multi-layer load refuses wrong fingerprint BEFORE payload read
    (sdir2 / meta2["hot_state_file"]).unlink()
    with pytest.raises(ValueError, match="model_fingerprint mismatch"):
        TorchHorizonMLASession.load_session(sdir2, expected_model_fingerprint=fp_wrong)


def test_validate_session_handoff_blocks_path_traversal_and_bad_version(tmp_path: Path) -> None:
    sdir = tmp_path / "bad_session"
    sdir.mkdir()
    (sdir / "session_meta.json").write_text(
        json.dumps(
            {
                "format_version": True,
                "session_type": "single_layer",
                "hot_state_file": "../escape.pt",
                "layer": {"offset": 10, "kv_lora_rank": 16, "qk_rope_head_dim": 8, "box_block_size": 16},
            }
        )
    )
    with pytest.raises(ValueError, match="format_version"):
        validate_session_handoff(sdir)

    (sdir / "session_meta.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "session_type": "single_layer",
                "hot_state_file": "../escape.pt",
                "layer": {"offset": 10, "kv_lora_rank": 16, "qk_rope_head_dim": 8, "box_block_size": 16},
            }
        )
    )
    with pytest.raises(ValueError, match="escapes session directory"):
        validate_session_handoff(sdir, check_payload_files=False)


def test_qwen4_and_gqa_handoff_model_fingerprint(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    import horizonkv
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        save_qwen4_session,
    )

    fp_q4 = compute_model_fingerprint(
        {"arch": "qwen4_moe", "n_kv_heads": 2, "head_dim": 32, "idx_dim": 16, "weights": "q4-nvfp4"}
    )
    fp_other = compute_model_fingerprint(
        {"arch": "qwen4_moe", "n_kv_heads": 2, "head_dim": 32, "idx_dim": 16, "weights": "q4-other"}
    )

    c = HorizonQwen4LayerCache(
        n_kv_heads=2,
        head_dim=32,
        idx_dim=16,
        compress_ratio=4,
        disk_path=tmp_path / "q4_live",
        hot_window=8,
        async_prefetch=False,
    )
    try:
        # 24 tokens -> 4 cold blocks (16 tokens) + 8 hot
        k_cold = mx.random.normal((1, 2, 16, 32)).astype(mx.bfloat16)
        v_cold = mx.random.normal((1, 2, 16, 32)).astype(mx.bfloat16)
        bk_cold = mx.random.normal((1, 4, 16)).astype(mx.float16)
        c.append_blocks(k_cold, v_cold, bk_cold)
        k_hot = mx.random.normal((1, 2, 8, 32)).astype(mx.bfloat16)
        v_hot = mx.random.normal((1, 2, 8, 32)).astype(mx.bfloat16)
        c.update_hot(k_hot, v_hot, 8)
        c.offset = 24

        sdir = tmp_path / "q4_saved"
        save_qwen4_session([c], sdir, model_id="example/qwen4-tiny", model_fingerprint=fp_q4)

        rep = validate_session_handoff(
            sdir,
            expected_family="qwen4",
            expected_model_fingerprint=fp_q4,
            expected_layer_schema={"num_full_attn_layers": 1, "head_dim": 32, "compress_ratio": 4},
        )
        assert rep["valid"] is True
        assert rep["family"] == "qwen4"
        assert rep["model_hash"] == fp_q4["sha256"]

        loaded = horizonkv.load_session(sdir, expected_model_fingerprint=fp_q4)
        assert loaded[0].offset == 24
        close_qwen4_cache(loaded)

        # Delete state.npz to prove mismatch refusal fires before opening payload
        meta = json.loads((sdir / "meta.json").read_text())
        (sdir / meta["state_file"]).unlink()
        with pytest.raises(ValueError, match="model_fingerprint mismatch"):
            load_qwen4_session(sdir, expected_model_fingerprint=fp_other)
    finally:
        close_qwen4_cache([c])

    # Layer schema hash stability sanity check
    h1 = compute_layer_schema_hash({"n_layers": 40, "page_tokens": 16})
    h2 = compute_layer_schema_hash({"page_tokens": 16, "n_layers": 40})
    assert h1 == h2 and len(h1) == 64


def test_qwen4_handoff_validates_nonzero_sbox_record_size(tmp_path: Path) -> None:
    """Regression: Qwen4 .sbox record size is 2*Di + 4 bytes (includes 2-byte uint16 alignment pad)."""
    mx = pytest.importorskip("mlx.core")
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        save_qwen4_session,
    )

    fp = compute_model_fingerprint({"arch": "qwen4_moe", "n_kv_heads": 2, "head_dim": 16, "idx_dim": 16})
    c = HorizonQwen4LayerCache(
        n_kv_heads=2,
        head_dim=16,
        idx_dim=16,
        compress_ratio=4,
        disk_path=tmp_path / "q4_sbox_live",
        hot_window=8,
        async_prefetch=False,
    )
    try:
        # 256 cold tokens = 64 blocks = 1 complete super-box (default sbox_size=64 -> 2*16 + 4 = 36 bytes)
        c.append_blocks(
            mx.random.normal((1, 2, 256, 16)).astype(mx.bfloat16),
            mx.random.normal((1, 2, 256, 16)).astype(mx.bfloat16),
            mx.random.normal((1, 64, 16)).astype(mx.float16),
        )
        c.update_hot(
            mx.random.normal((1, 2, 8, 16)).astype(mx.bfloat16),
            mx.random.normal((1, 2, 8, 16)).astype(mx.bfloat16),
            8,
        )
        c.offset = 264
        assert c.n_sboxes == 1

        sdir = tmp_path / "q4_sbox_saved"
        save_qwen4_session([c], sdir, model_id="example/qwen4-sbox", model_fingerprint=fp)

        from horizonkv.handoff import compare_session_handoff

        rep = validate_session_handoff(sdir, expected_family="qwen4", expected_model_fingerprint=fp)
        assert rep["valid"] is True
        cmp_rep = compare_session_handoff(sdir, sdir, expected_family="qwen4", expected_model_fingerprint=fp)
        assert cmp_rep["exact_match"] is True
    finally:
        close_qwen4_cache([c])


def test_encrypted_torch_mla_handoff_validation_and_tamper(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from horizonkv.crypto import L4IntegrityError, generate_l4_key
    from horizonkv.torch_mla import TorchHorizonMLACache

    key = generate_l4_key()
    fp = compute_model_fingerprint({"arch": "deepseek_v3", "encrypted": True})
    sdir = tmp_path / "enc_torch"
    c = TorchHorizonMLACache(
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        sink=4,
        hot_window=8,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "enc_live",
        box_block_size=8,
        sbox_size=4,
        encrypt_l4=True,
        encryption_key=key,
    )
    c.update(torch.randn((44, 16)), torch.randn((44, 8)))
    c.save_session(sdir, model_fingerprint=fp, encryption_key=key)
    c.close()

    rep = validate_session_handoff(
        sdir,
        expected_family="torch_mla",
        expected_model_fingerprint=fp,
    )
    assert rep["valid"] is True and rep["encrypted"] is True

    # Reload with matching key and fingerprint succeeds
    r = TorchHorizonMLACache.load_session(sdir, expected_model_fingerprint=fp, encryption_key=key)
    assert r.offset == 44
    r.close()

    # Tampering model_hash on disk fails fingerprint check / HMAC before decrypting
    meta_path = sdir / "session_meta.json"
    meta = json.loads(meta_path.read_text())
    meta["model_hash"] = "0" * 64
    meta_path.write_text(json.dumps(meta))
    with pytest.raises((ValueError, L4IntegrityError)):
        TorchHorizonMLACache.load_session(sdir, encryption_key=key)


def test_gqa_and_delta_softmax_model_fingerprint_roundtrip(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    import horizonkv
    from horizonkv.delta_softmax import HorizonDeltaSoftmaxL4Cache
    from horizonkv.gqa_cache import HorizonGQACache

    fp_ok = compute_model_fingerprint({"arch": "qwen35", "rev": "ok"})
    fp_bad = compute_model_fingerprint({"arch": "qwen35", "rev": "bad"})

    # GQA round-trip and refusal before payload read
    gc = HorizonGQACache(
        n_q=4,
        n_kv=2,
        head_dim=16,
        layer_idx=0,
        hot_window=8,
        sink=2,
        k_ep=[0, 0],
        l4_mask=[True, True],
        disk_dir=tmp_path / "gqa_live",
        box_block_size=8,
    )
    try:
        st = gc.layer_state
        st.l4_archives[0].append_evicted(
            np.ones((8, 16), dtype=np.int8),
            np.ones((8, 16), dtype=np.int8),
            np.ones((8,), dtype=np.float16),
            np.ones((8,), dtype=np.float16),
            np.arange(2, 10, dtype=np.int32),
        )
        st.t = 12
        gdir = tmp_path / "gqa_sess"
        horizonkv.save_session([gc], gdir, model_fingerprint=fp_ok)
        rep = validate_session_handoff(gdir, expected_family="gqa", expected_model_fingerprint=fp_ok)
        assert rep["valid"] is True
        gl = horizonkv.load_session(gdir, expected_model_fingerprint=fp_ok)
        assert gl[0].offset == 12
        horizonkv.close_cache(gl)
        with pytest.raises(ValueError, match="model_fingerprint mismatch"):
            horizonkv.load_session(gdir, expected_model_fingerprint=fp_bad)
    finally:
        gc.close()

    # Delta-Softmax round-trip and refusal before payload read
    dc = HorizonDeltaSoftmaxL4Cache(
        block_size=4,
        evict_eps=0.01,
        max_pages=2,
        sink_blocks=0,
        recent_blocks=0,
        n_kv_heads=2,
        head_dim=16,
        nvme_dir=tmp_path / "ds_live",
        layer_idx=0,
    )
    try:
        k = mx.random.normal((1, 2, 8, 16)).astype(mx.float32)
        v = mx.random.normal((1, 2, 8, 16)).astype(mx.float32)
        u = mx.zeros((1, 2, 8, 16), dtype=mx.float32)
        beta = mx.zeros((1, 2, 8), dtype=mx.float32)
        kappa = mx.ones((2,), dtype=mx.float32)
        for s0 in (0, 4):
            ks, vs = k[:, :, s0 : s0 + 4, :], v[:, :, s0 : s0 + 4, :]
            us, bs = u[:, :, s0 : s0 + 4, :], beta[:, :, s0 : s0 + 4]
            dc.prepare_subblock(ks, vs, us, bs, kappa)
            dc.commit_subblock(ks, vs, us, bs, None)
        ddir = tmp_path / "ds_sess"
        horizonkv.save_session([dc], ddir, model_fingerprint=fp_ok)
        rep_d = validate_session_handoff(ddir, expected_family="delta_softmax", expected_model_fingerprint=fp_ok)
        assert rep_d["valid"] is True
        dl = horizonkv.load_session(ddir, expected_model_fingerprint=fp_ok)
        assert dl[0].offset == 8
        horizonkv.close_cache(dl)
        with pytest.raises(ValueError, match="model_fingerprint mismatch"):
            horizonkv.load_session(ddir, expected_model_fingerprint=fp_bad)
    finally:
        dc.close()


def test_compare_session_handoff_torch_mla_and_cli(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from horizonkv.cli import main as cli_main
    from horizonkv.handoff import compare_session_handoff
    from horizonkv.torch_mla import TorchHorizonMLACache

    torch.manual_seed(830)
    c_in = torch.randn((44, 16), dtype=torch.float32)
    pe_in = torch.randn((44, 8), dtype=torch.float32)
    fp = compute_model_fingerprint({"arch": "deepseek_v3", "kv_lora_rank": 16, "qk_rope_head_dim": 8})

    dir_a = tmp_path / "mla_ref"
    dir_b = tmp_path / "mla_cand"
    for idx, out_dir in enumerate((dir_a, dir_b)):
        c = TorchHorizonMLACache(
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            sink=4,
            hot_window=8,
            device="cpu",
            dtype=torch.float32,
            disk_path=tmp_path / f"live_{idx}",
            box_block_size=8,
            sbox_size=4,
        )
        try:
            c.update(c_in.clone(), pe_in.clone())
            c.save_session(out_dir, model_fingerprint=fp)
        finally:
            c.close()

    rep = compare_session_handoff(
        dir_b, dir_a, expected_family="torch_mla", expected_model_fingerprint=fp
    )
    assert rep["exact_match"] is True
    assert rep["cold_files_compared"] >= 2
    assert rep["hot_max_abs_diff"] == 0.0

    # CLI verify-handoff (validate-only and reference comparison)
    assert cli_main(["verify-handoff", str(dir_b), "--family", "torch_mla", "--model-fingerprint", fp["sha256"]]) == 0
    assert cli_main(["verify-handoff", str(dir_b), "--reference", str(dir_a), "--json"]) == 0

    # Corrupt 1 byte in a cold .mla.blk payload -> strict comparison and CLI must both reject
    meta = json.loads((dir_b / "session_meta.json").read_text(encoding="utf-8"))
    blk_p = dir_b / meta["layer"]["blk_file"]
    raw = bytearray(blk_p.read_bytes())
    raw[0] ^= 0x01
    blk_p.write_bytes(bytes(raw))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        compare_session_handoff(dir_b, dir_a, expected_family="torch_mla")
    assert cli_main(["verify-handoff", str(dir_b), "--reference", str(dir_a)]) == 1


def test_compare_session_handoff_qwen4_bit_exact_and_drift_detection(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    from horizonkv.handoff import compare_session_handoff
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        save_qwen4_session,
    )

    mx.random.seed(831)
    k_cold = mx.random.normal((1, 2, 16, 32)).astype(mx.bfloat16)
    v_cold = mx.random.normal((1, 2, 16, 32)).astype(mx.bfloat16)
    bk_cold = mx.random.normal((1, 4, 16)).astype(mx.float16)
    k_hot = mx.random.normal((1, 2, 8, 32)).astype(mx.bfloat16)
    v_hot = mx.random.normal((1, 2, 8, 32)).astype(mx.bfloat16)
    fp_q4 = compute_model_fingerprint({"arch": "qwen4_exp", "head_dim": 32, "idx_dim": 16})

    dir_ref = tmp_path / "q4_ref"
    dir_cand = tmp_path / "q4_cand"
    for idx, sdir in enumerate((dir_ref, dir_cand)):
        c = HorizonQwen4LayerCache(
            n_kv_heads=2,
            head_dim=32,
            idx_dim=16,
            compress_ratio=4,
            disk_path=tmp_path / f"q4_live_{idx}",
            hot_window=8,
            async_prefetch=False,
        )
        try:
            c.append_blocks(k_cold, v_cold, bk_cold)
            c.update_hot(k_hot, v_hot, 8)
            c.offset = 24
            save_qwen4_session([c], sdir, model_id="example/qwen4-tiny", model_fingerprint=fp_q4)
        finally:
            close_qwen4_cache([c])

    rep = compare_session_handoff(
        dir_cand, dir_ref, expected_family="qwen4", expected_model_fingerprint=fp_q4
    )
    assert rep["exact_match"] is True
    assert rep["cold_files_compared"] == 3  # .kv, .idx, .sbox

    # Flip 1 byte in .idx and confirm bit-exact comparison catches it
    meta = json.loads((dir_cand / "meta.json").read_text(encoding="utf-8"))
    idx_p = dir_cand / f"{meta['layers'][0]['rel_disk_prefix']}.idx"
    raw = bytearray(idx_p.read_bytes())
    raw[-1] ^= 0xFF
    idx_p.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        compare_session_handoff(dir_cand, dir_ref, expected_family="qwen4")


def test_native_c_header_matches_all_zig_exports() -> None:
    """Every `pub export fn` in horizonkv/_native/*.zig must match horizonkv/_native/hkv_native.h."""
    import re
    import shutil
    import subprocess

    native_dir = Path(__file__).resolve().parent.parent / "horizonkv" / "_native"
    header_path = native_dir / "hkv_native.h"
    assert header_path.is_file(), f"Missing C ABI header: {header_path}"
    header_text = header_path.read_text(encoding="utf-8")

    # Parse all `pub export fn <name>(<params>)` across all .zig sources
    zig_exports: dict[str, int] = {}
    zig_fn_re = re.compile(r"pub\s+export\s+fn\s+([A-Za-z0-9_]+)\s*\(([^)]*)\)", re.MULTILINE | re.DOTALL)
    for zig_path in sorted(native_dir.glob("*.zig")):
        src = zig_path.read_text(encoding="utf-8")
        for m in zig_fn_re.finditer(src):
            name = m.group(1)
            params_raw = [p.strip() for p in m.group(2).split(",") if p.strip()]
            zig_exports[name] = len(params_raw)

    assert len(zig_exports) >= 20, f"Unexpectedly few Zig exports found: {zig_exports}"

    # Parse C declarations in hkv_native.h
    c_fn_re = re.compile(
        r"^(?:int|ptrdiff_t|uint32_t|size_t|void)\s+(hkv_[A-Za-z0-9_]+)\s*\(([^)]*)\)\s*;",
        re.MULTILINE | re.DOTALL,
    )
    c_decls: dict[str, int] = {}
    for m in c_fn_re.finditer(header_text):
        name = m.group(1)
        body = m.group(2).strip()
        if body in ("", "void"):
            c_decls[name] = 0
        else:
            c_decls[name] = len([p.strip() for p in body.split(",") if p.strip()])

    assert set(c_decls.keys()) == set(zig_exports.keys()), (
        f"Header/Zig export mismatch: missing_in_h={sorted(set(zig_exports) - set(c_decls))}, "
        f"extra_in_h={sorted(set(c_decls) - set(zig_exports))}"
    )
    for name, z_argc in zig_exports.items():
        assert c_decls[name] == z_argc, f"Arity mismatch for {name}: header={c_decls[name]} vs zig={z_argc}"

    # Optional C99 syntax check when a host C compiler is available
    cc = shutil.which("cc") or shutil.which("clang") or shutil.which("gcc")
    if cc is not None:
        proc = subprocess.run(
            [cc, "-x", "c", "-std=c99", "-Wall", "-Wextra", "-Werror", "-fsyntax-only", str(header_path)],
            capture_output=True,
            text=True,
        )
        assert proc.returncode == 0, f"C99 header syntax check failed:\n{proc.stderr}"
