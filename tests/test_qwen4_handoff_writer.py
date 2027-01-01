"""Tests for zero-MLX Qwen4HandoffWriter (Issue #27 cross-engine prefill handoff)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from horizonkv.cli import main as cli_main
from horizonkv.crypto import L4SessionCipher, generate_l4_key
from horizonkv.handoff import (
    compare_session_handoff,
    compute_model_fingerprint,
    validate_session_handoff,
)
from horizonkv.qwen4_handoff import (
    Qwen4HandoffWriter,
    pack_qwen4_sboxes,
    quantize_qwen4_kv_blocks,
)


def _bf16_bits_from_f32(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest-even float32 -> raw uint16 bfloat16 bit representation."""
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    u32_rounded = u32 + np.uint32(0x7FFF) + lsb
    return (u32_rounded >> np.uint32(16)).astype(np.uint16)


def test_pack_qwen4_sboxes_outward_rounding_soundness() -> None:
    """Prove 0 outward-rounding violations across random, tiny, huge, and zero QSAIndexer keys."""
    rng = np.random.default_rng(20261229)
    sb_sz, idx_dim = 64, 128
    # 6 super-boxes: normal, very small subnormals, large values, all-zero, mixed signs
    blocks = [
        rng.normal(0.0, 2.5, size=(sb_sz, idx_dim)).astype(np.float16),
        (rng.normal(0.0, 1e-4, size=(sb_sz, idx_dim))).astype(np.float16),
        (rng.uniform(-4000.0, 4000.0, size=(sb_sz, idx_dim))).astype(np.float16),
        np.zeros((sb_sz, idx_dim), dtype=np.float16),
        rng.uniform(-0.01, 0.01, size=(sb_sz, idx_dim)).astype(np.float16),
        rng.normal(100.0, 50.0, size=(sb_sz, idx_dim)).astype(np.float16),
    ]
    all_keys = np.concatenate(blocks, axis=0)
    srecs = pack_qwen4_sboxes(all_keys, sbox_size=sb_sz)
    assert srecs.shape == (len(blocks),)
    assert srecs.dtype.itemsize == 2 * idx_dim + 4
    assert np.all(srecs["pad"] == 0)

    for bi, blk in enumerate(blocks):
        kf = blk.astype(np.float32)
        s = np.float32(srecs["bscale"][bi])
        lo = srecs["bmin"][bi].astype(np.float32) * s
        hi = srecs["bmax"][bi].astype(np.float32) * s
        assert int(np.sum(kf < lo[None, :])) == 0
        assert int(np.sum(kf > hi[None, :])) == 0


def test_qwen4_handoff_writer_streaming_matches_oneshot_bit_exact(tmp_path: Path) -> None:
    """Chunked streaming writes must match one-shot write_full_attn_layer_from_kv bit-for-bit."""
    rng = np.random.default_rng(27)
    num_layers = 4
    # Layer 0 & 2: linear GatedDeltaNet; Layer 1 & 3: full attention
    G, D, Di, r, sb_sz, hot_w = 2, 32, 16, 4, 8, 24
    # T = 75 -> 18 complete blocks (2 full super-boxes + 2 sbox_tail_n) + 3 sub-block tail tokens
    T = 75
    n_blks = T // r
    n_fl = n_blks * r

    fp = compute_model_fingerprint(
        {"arch": "qwen4_moe", "num_layers": num_layers, "n_kv_heads": G, "head_dim": D, "idx_dim": Di}
    )

    k_data = {li: _bf16_bits_from_f32(rng.normal(0.0, 1.0, size=(1, G, T, D))) for li in (1, 3)}
    v_data = {li: _bf16_bits_from_f32(rng.normal(0.0, 1.0, size=(1, G, T, D))) for li in (1, 3)}
    bk_data = {li: rng.normal(0.0, 1.0, size=(1, n_blks, Di)).astype(np.float16) for li in (1, 3)}
    idx_tail_data = {li: _bf16_bits_from_f32(rng.normal(0.0, 1.0, size=(1, T - n_fl, Di))) for li in (1, 3)}
    ssm_slot0 = rng.normal(0.0, 1.0, size=(1, 4, 8)).astype(np.float32)
    ssm_slot1 = _bf16_bits_from_f32(rng.normal(0.0, 1.0, size=(1, 4, 16)))

    dir_stream = tmp_path / "stream_session"
    with Qwen4HandoffWriter(
        dir_stream, num_layers=num_layers, model_id="example/qwen4-test", model_fingerprint=fp
    ) as w:
        w.set_linear_layer_state(0, [ssm_slot0, (ssm_slot1, "bfloat16")])
        w.set_linear_layer_state(2, [ssm_slot0 * 2.0, None])
        for li in (1, 3):
            w.configure_full_attn_layer(
                li,
                n_kv_heads=G,
                head_dim=D,
                idx_dim=Di,
                compress_ratio=r,
                sbox_size=sb_sz,
                hot_window=hot_w,
                refresh_interval=16,
            )
            # Stream in irregular chunk sizes (5, 7, 6 blocks = 18 blocks)
            for b0, b1 in ((0, 5), (5, 12), (12, 18)):
                w.append_cold_blocks(
                    li,
                    (k_data[li][:, :, b0 * r : b1 * r, :], "bfloat16"),
                    (v_data[li][:, :, b0 * r : b1 * r, :], "bfloat16"),
                    bk_data[li][:, b0:b1, :],
                )
            w.set_full_attn_hot_state(
                li,
                offset=T,
                hot_start=T - hot_w,
                hot_k=(k_data[li][:, :, T - hot_w : T, :], "bfloat16"),
                hot_v=(v_data[li][:, :, T - hot_w : T, :], "bfloat16"),
                kv_tail_k=(k_data[li][:, :, n_fl:T, :], "bfloat16"),
                kv_tail_v=(v_data[li][:, :, n_fl:T, :], "bfloat16"),
                idx_tail=(idx_tail_data[li], "bfloat16"),
            )
        w.finalize()

    dir_oneshot = tmp_path / "oneshot_session"
    with Qwen4HandoffWriter(
        dir_oneshot, num_layers=num_layers, model_id="example/qwen4-test", model_fingerprint=fp
    ) as w:
        w.set_linear_layer_state(0, [ssm_slot0, (ssm_slot1, "bfloat16")])
        w.set_linear_layer_state(2, [ssm_slot0 * 2.0, None])
        for li in (1, 3):
            w.configure_full_attn_layer(
                li,
                n_kv_heads=G,
                head_dim=D,
                idx_dim=Di,
                compress_ratio=r,
                sbox_size=sb_sz,
                hot_window=hot_w,
                refresh_interval=16,
            )
            w.write_full_attn_layer_from_kv(
                li,
                (k_data[li], "bfloat16"),
                (v_data[li], "bfloat16"),
                bk_data[li],
                idx_tail=(idx_tail_data[li], "bfloat16"),
                archive_chunk_tokens=16,
            )
        w.finalize()

    # Validate structure, super-box invariant, and bit-exact handoff comparison
    val = validate_session_handoff(
        dir_stream,
        expected_family="qwen4",
        expected_model_fingerprint=fp,
        expected_layer_schema={
            "num_layers": 4,
            "num_full_attn_layers": 2,
            "n_kv_heads": G,
            "head_dim": D,
            "idx_dim": Di,
            "compress_ratio": r,
            "sbox_size": sb_sz,
        },
    )
    assert val["valid"] is True
    assert val["offset"] == T
    assert val["files_checked"] == 1 + 2 * 3  # state.npz + 2 * (.kv, .idx, .sbox)

    cmp = compare_session_handoff(
        dir_stream,
        dir_oneshot,
        expected_family="qwen4",
        expected_model_fingerprint=fp,
        strict=True,
    )
    assert cmp["exact_match"] is True
    assert cmp["cold_files_compared"] == 6
    assert cmp["hot_max_abs_diff"] == 0.0

    # CLI verify-handoff passes end-to-end
    assert cli_main(["verify-handoff", str(dir_stream), "--reference", str(dir_oneshot), "--family", "qwen4"]) == 0

    # Verify lossless uint16 bf16 bits and super-box tail in state.npz
    stream_meta = json.loads((dir_stream / "meta.json").read_text(encoding="utf-8"))
    with np.load(dir_stream / stream_meta["state_file"], allow_pickle=False) as npz:
        assert npz["L01_hot_k"].dtype == np.uint16
        assert np.array_equal(npz["L01_hot_k"], k_data[1][:, :, T - hot_w : T, :])
        assert npz["L01_sbox_tail"].shape == (2, Di)
        assert np.array_equal(npz["L01_sbox_tail"], bk_data[1][0, 16:18, :])
        assert np.array_equal(npz["L00_s1"], ssm_slot1)


def test_qwen4_handoff_writer_encrypted_roundtrip_and_atomic_replacement(tmp_path: Path) -> None:
    """Verify AES-256-GCM AEAD encryption (production 16 KiB .idx pages + HMAC manifest) and gen_<id>/ replacement."""
    rng = np.random.default_rng(99)
    key = generate_l4_key()
    G, D, Di, r, sb_sz = 2, 16, 128, 4, 64
    # 66 blocks -> 1 complete 64-block (16 KiB) encrypted .idx Super-Box page + 2 tail blocks in state.npz.enc
    T = 66 * r
    fp = compute_model_fingerprint({"arch": "qwen4_moe", "encrypted": True})

    sdir = tmp_path / "enc_q4"
    k_arr = rng.normal(0.0, 1.0, size=(1, G, T, D)).astype(np.float32)
    v_arr = rng.normal(0.0, 1.0, size=(1, G, T, D)).astype(np.float32)
    bk_arr = rng.normal(0.0, 1.0, size=(1, T // r, Di)).astype(np.float16)

    with Qwen4HandoffWriter(
        sdir, num_layers=1, model_id="example/qwen4-enc", model_fingerprint=fp, encryption_key=key
    ) as w:
        w.configure_full_attn_layer(0, n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, sbox_size=sb_sz, hot_window=8)
        w.write_full_attn_layer_from_kv(0, k_arr, v_arr, bk_arr)
        w.finalize()

    rep = validate_session_handoff(sdir, expected_family="qwen4", expected_model_fingerprint=fp)
    assert rep["valid"] is True and rep["encrypted"] is True

    # Decrypt manifest MAC, state.npz.enc, .kv, encrypted 16 KiB .idx Super-Box page, and .sbox
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    rel_l0 = meta["layers"][0]["rel_disk_prefix"]
    assert (sdir / f"{rel_l0}.idx").stat().st_size == sb_sz * 2 * Di + 20  # 16,384 B + 20 B AEAD = 16,404 B
    enc_meta = meta["encryption"]
    sc = L4SessionCipher.from_metadata(enc_meta, key)
    try:
        from horizonkv.qwen4_handoff import _canonical_qwen4_manifest_bytes

        sc.verify_manifest(_canonical_qwen4_manifest_bytes(meta), enc_meta["manifest_mac_hex"])
        raw_enc_state = (sdir / meta["state_file"]).read_bytes()
        assert hashlib.sha256(raw_enc_state).hexdigest() == meta["state_sha256"]
        dec_state = sc.decrypt_blob("state_npz", raw_enc_state, context=meta["state_save_id"].encode("ascii"))
        import io

        with np.load(io.BytesIO(dec_state), allow_pickle=False) as npz:
            assert npz["L00_sbox_tail"].shape == (2, Di)
            assert np.array_equal(npz["L00_sbox_tail"], bk_arr[0, sb_sz : sb_sz + 2, :])

        lc = sc.for_layer(0)
        lc.restore_state(meta["layers"][0]["crypto_state"])
        kv_expected = quantize_qwen4_kv_blocks(k_arr, v_arr, n_kv_heads=G, compress_ratio=r, head_dim=D)
        dec_kv = lc.decrypt_records("kv", 0, (sdir / f"{rel_l0}.kv").read_bytes(), kv_expected.dtype.itemsize)
        assert dec_kv == kv_expected.tobytes()
        idx_page_plain_sz = sb_sz * 2 * Di
        assert idx_page_plain_sz == 16384
        dec_idx_page = lc.decrypt_records("idx_page", 0, (sdir / f"{rel_l0}.idx").read_bytes(), idx_page_plain_sz)
        assert np.array_equal(np.frombuffer(dec_idx_page, dtype=np.float16).reshape(sb_sz, Di), bk_arr[0, :sb_sz, :])
        sbox_expected = pack_qwen4_sboxes(bk_arr[0, :sb_sz, :], sbox_size=sb_sz)
        dec_sbox = lc.decrypt_records("sbox", 0, (sdir / f"{rel_l0}.sbox").read_bytes(), sbox_expected.dtype.itemsize)
        assert dec_sbox == sbox_expected.tobytes()
    finally:
        sc.release()

    # Atomic generation replacement on existing session_dir -> creates gen_<id>/ and cleans old root files
    with Qwen4HandoffWriter(
        sdir, num_layers=1, model_id="example/qwen4-enc-v2", model_fingerprint=fp, encryption_key=key
    ) as w:
        w.configure_full_attn_layer(0, n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, sbox_size=sb_sz, hot_window=8)
        w.write_full_attn_layer_from_kv(0, k_arr, v_arr, bk_arr)
        w.finalize()

    meta2 = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    assert meta2["state_file"].startswith("gen_")
    assert meta2["layers"][0]["rel_disk_prefix"].startswith("gen_")
    assert validate_session_handoff(sdir, expected_family="qwen4", expected_model_fingerprint=fp)["valid"] is True


def test_qwen4_handoff_writer_refusals_and_abort_cleanup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sdir = tmp_path / "bad_q4"
    # Skewed full-attention offsets must be refused and clean up temp files
    with pytest.raises(ValueError, match="skewed"):
        with Qwen4HandoffWriter(sdir, num_layers=2) as w:
            w.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
            w.configure_full_attn_layer(1, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
            w.set_full_attn_hot_state(0, offset=0)
            w.set_full_attn_hot_state(1, offset=0)
            # Append 4 blocks to layer 1 (offset 16) while layer 0 stays at offset 0
            rng_s = np.random.default_rng(1)
            w.append_cold_blocks(
                1,
                rng_s.normal(size=(1, 2, 16, 16)).astype(np.float32),
                rng_s.normal(size=(1, 2, 16, 16)).astype(np.float32),
                rng_s.normal(size=(1, 4, 8)).astype(np.float16),
            )
            w.set_full_attn_hot_state(1, offset=16)
            w.finalize()
    assert not (sdir / "meta.json").exists()
    assert list(sdir.glob(".L*.tmp_*")) == []

    # Missing idx_tail for unaligned T=7 (r=4, rem=3) must fail BEFORE writing any cold blocks
    sdir_tail = tmp_path / "bad_tail"
    rng = np.random.default_rng(7)
    with Qwen4HandoffWriter(sdir_tail, num_layers=1) as w:
        w.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
        with pytest.raises(ValueError, match="idx_tail"):
            w.write_full_attn_layer_from_kv(
                0,
                rng.normal(size=(1, 2, 7, 16)).astype(np.float32),
                rng.normal(size=(1, 2, 7, 16)).astype(np.float32),
                rng.normal(size=(1, 1, 8)).astype(np.float16),
                idx_tail=None,
            )
        assert w._full_layers[0].n_blocks == 0

    # Post-commit reclamation failure must NOT trigger abort() or delete the committed generation
    sdir_reclaim = tmp_path / "reclaim_fail"
    with Qwen4HandoffWriter(sdir_reclaim, num_layers=1) as w:
        w.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
        w.write_full_attn_layer_from_kv(
            0,
            rng.normal(size=(1, 2, 32, 16)).astype(np.float32),
            rng.normal(size=(1, 2, 32, 16)).astype(np.float32),
            rng.normal(size=(1, 8, 8)).astype(np.float16),
        )
        w.finalize()

    import horizonkv.qwen4_handoff as q4h_mod

    def _boom(*args, **kwargs):
        raise OSError("simulated reclamation failure")

    monkeypatch.setattr(q4h_mod, "reclaim_superseded_generations", _boom)
    with pytest.raises(OSError, match="simulated reclamation failure"):
        with Qwen4HandoffWriter(sdir_reclaim, num_layers=1, model_id="committed-v2") as w:
            w.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
            w.write_full_attn_layer_from_kv(
                0,
                rng.normal(size=(1, 2, 32, 16)).astype(np.float32),
                rng.normal(size=(1, 2, 32, 16)).astype(np.float32),
                rng.normal(size=(1, 8, 8)).astype(np.float16),
            )
            w.finalize()
    monkeypatch.undo()
    # Newly committed gen_<id> must still exist and validate cleanly!
    rep_after = validate_session_handoff(sdir_reclaim, expected_family="qwen4")
    assert rep_after["valid"] is True
    assert json.loads((sdir_reclaim / "meta.json").read_text(encoding="utf-8"))["model_id"] == "committed-v2"

    # Overlapping concurrent finalizers (both initial empty dir AND replacement) serialized by writer lock
    import threading

    sdir_conc = tmp_path / "concurrent_initial"
    k_c = rng.normal(size=(1, 2, 32, 16)).astype(np.float32)
    v_c = rng.normal(size=(1, 2, 32, 16)).astype(np.float32)
    bk_c = rng.normal(size=(1, 8, 8)).astype(np.float16)

    orig_reclaim = q4h_mod.reclaim_superseded_generations
    orig_lock_enter = q4h_mod.SessionWriterLock.__enter__
    a_entered_reclaim = threading.Event()
    b_entered_lock = threading.Event()
    errors: list[BaseException] = []

    def _coordinated_enter(self):
        if a_entered_reclaim.is_set() and not b_entered_lock.is_set():
            b_entered_lock.set()
        return orig_lock_enter(self)

    def _coordinated_reclaim(*args, **kwargs):
        if not a_entered_reclaim.is_set():
            a_entered_reclaim.set()
            # Wait until thread B actually enters SessionWriterLock.__enter__ and blocks on the lock
            b_entered_lock.wait(timeout=3.0)
        return orig_reclaim(*args, **kwargs)

    monkeypatch.setattr(q4h_mod.SessionWriterLock, "__enter__", _coordinated_enter)
    monkeypatch.setattr(q4h_mod, "reclaim_superseded_generations", _coordinated_reclaim)
    w_a = Qwen4HandoffWriter(sdir_conc, num_layers=1, model_id="writer-a")
    w_b = Qwen4HandoffWriter(sdir_conc, num_layers=1, model_id="writer-b")
    w_a.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
    w_b.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
    w_a.write_full_attn_layer_from_kv(0, k_c, v_c, bk_c)
    w_b.write_full_attn_layer_from_kv(0, k_c, v_c, bk_c)

    def _fin_a():
        try:
            w_a.finalize()
        except BaseException as exc:
            errors.append(exc)

    def _fin_b():
        try:
            a_entered_reclaim.wait(timeout=3.0)
            w_b.finalize()
        except BaseException as exc:
            errors.append(exc)

    t_a = threading.Thread(target=_fin_a)
    t_b = threading.Thread(target=_fin_b)
    t_a.start()
    t_b.start()
    t_a.join(timeout=10.0)
    t_b.join(timeout=10.0)
    monkeypatch.undo()
    assert not t_a.is_alive() and not t_b.is_alive()
    assert b_entered_lock.is_set()
    assert errors == []
    # Active manifest MUST point to a complete, intact generation (writer-b finalized second and survived!)
    assert validate_session_handoff(sdir_conc, expected_family="qwen4")["valid"] is True
    assert json.loads((sdir_conc / "meta.json").read_text(encoding="utf-8"))["model_id"] == "writer-b"

    # Mid-append disk write failure must abort fail-closed and reject subsequent retries/finalize
    sdir_iofail = tmp_path / "append_iofail"
    orig_write = q4h_mod._write_all_fd
    write_calls = {"n": 0}

    def _fail_second_write(fd, data):
        write_calls["n"] += 1
        if write_calls["n"] == 2:
            raise OSError("simulated .idx disk full")
        return orig_write(fd, data)

    monkeypatch.setattr(q4h_mod, "_write_all_fd", _fail_second_write)
    w_fail = Qwen4HandoffWriter(sdir_iofail, num_layers=1)
    w_fail.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
    with pytest.raises(OSError, match="simulated .idx disk full"):
        w_fail.append_cold_blocks(0, k_c[:, :, :16, :], v_c[:, :, :16, :], bk_c[:, :4, :])
    monkeypatch.undo()
    assert not w_fail._target_dir.exists()
    with pytest.raises(RuntimeError, match="closed/aborted"):
        w_fail.finalize()

    # Optional dec_k/v geometry and dec_pos dtype/bounds/copy/dec_max_pos validation
    sdir_dec = tmp_path / "bad_dec"
    with Qwen4HandoffWriter(sdir_dec, num_layers=1) as w:
        w.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
        w.append_cold_blocks(0, k_c[:, :, :16, :], v_c[:, :, :16, :], bk_c[:, :4, :])
        with pytest.raises(ValueError, match="dec_k shape"):
            w.set_full_attn_hot_state(
                0,
                offset=16,
                dec_k=np.zeros((1, 4, 4, 16), dtype=np.float32),
                dec_v=np.zeros((1, 4, 4, 16), dtype=np.float32),
            )
        with pytest.raises(ValueError, match="integer dtype"):
            w.set_full_attn_hot_state(
                0,
                offset=16,
                dec_k=np.zeros((1, 2, 4, 16), dtype=np.float32),
                dec_v=np.zeros((1, 2, 4, 16), dtype=np.float32),
                dec_pos=np.array([-0.5, 0.75, 2.0, 3.0], dtype=np.float32),
                dec_max_pos=3,
            )
        with pytest.raises(ValueError, match="dec_pos entries must lie in"):
            w.set_full_attn_hot_state(
                0,
                offset=16,
                dec_k=np.zeros((1, 2, 4, 16), dtype=np.float32),
                dec_v=np.zeros((1, 2, 4, 16), dtype=np.float32),
                dec_pos=np.array([0, 1, 2, 4294967297], dtype=np.int64),
                dec_max_pos=15,
            )
        with pytest.raises(ValueError, match="dec_max_pos"):
            w.set_full_attn_hot_state(
                0,
                offset=16,
                dec_k=np.zeros((1, 2, 4, 16), dtype=np.float32),
                dec_v=np.zeros((1, 2, 4, 16), dtype=np.float32),
                dec_pos=np.array([0, 1, 2, 3], dtype=np.int32),
                dec_max_pos=16,
            )
        # Mutating caller's contiguous int32 dec_pos array after set_full_attn_hot_state must not alter stored copy
        caller_pos = np.array([0, 1, 2, 3], dtype=np.int32)
        w.set_full_attn_hot_state(
            0,
            offset=16,
            dec_k=np.zeros((1, 2, 4, 16), dtype=np.float32),
            dec_v=np.zeros((1, 2, 4, 16), dtype=np.float32),
            dec_pos=caller_pos,
            dec_max_pos=3,
        )
        caller_pos[:] = 99
        assert np.array_equal(w._full_layers[0].hot_arrays["_dec_pos"][0], np.array([0, 1, 2, 3], dtype=np.int32))

    # Corrupt sbox_tail_n caught by validate_session_handoff
    sdir_ok = tmp_path / "ok_q4"
    with Qwen4HandoffWriter(sdir_ok, num_layers=1) as w:
        w.configure_full_attn_layer(0, n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4, sbox_size=8, hot_window=8)
        w.write_full_attn_layer_from_kv(
            0,
            rng.normal(size=(1, 2, 32, 16)).astype(np.float32),
            rng.normal(size=(1, 2, 32, 16)).astype(np.float32),
            rng.normal(size=(1, 8, 8)).astype(np.float16),
        )
        w.finalize()
    meta_p = sdir_ok / "meta.json"
    meta = json.loads(meta_p.read_text(encoding="utf-8"))
    meta["layers"][0]["sbox_tail_n"] = 3  # 1 * 8 + 3 != 8
    meta_p.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(ValueError, match="super-box invariant"):
        validate_session_handoff(sdir_ok, expected_family="qwen4")


def test_qwen4_handoff_writer_torch_bfloat16_lossless(tmp_path: Path) -> None:
    """PyTorch CUDA/CPU bfloat16 tensors preserve exact raw uint16 bits in state.npz."""
    torch = pytest.importorskip("torch")
    torch.manual_seed(2701)
    G, D, Di, r = 2, 32, 16, 4
    T = 36  # 9 blocks
    k_bf16 = torch.randn((1, G, T, D), dtype=torch.bfloat16)
    v_bf16 = torch.randn((1, G, T, D), dtype=torch.bfloat16)
    bk_fp16 = torch.randn((1, T // r, Di), dtype=torch.float16)
    ssm_bf16 = torch.randn((1, 4, 16), dtype=torch.bfloat16)
    fp = compute_model_fingerprint({"arch": "qwen4_moe", "backend": "torch"})

    sdir = tmp_path / "torch_q4"
    with Qwen4HandoffWriter(sdir, num_layers=2, model_id="example/qwen4-torch", model_fingerprint=fp) as w:
        w.set_linear_layer_state(0, [ssm_bf16])
        w.configure_full_attn_layer(1, n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, sbox_size=8, hot_window=16)
        w.append_cold_blocks(1, k_bf16, v_bf16, bk_fp16)
        w.set_full_attn_hot_state(
            1,
            offset=T,
            hot_start=T - 16,
            hot_k=k_bf16[:, :, T - 16 : T, :],
            hot_v=v_bf16[:, :, T - 16 : T, :],
            dec_k=k_bf16[:, :, :4, :],
            dec_v=v_bf16[:, :, :4, :],
            dec_pos=torch.tensor(
                [0, 1, 2, 3], dtype=torch.int32, device="cuda" if torch.cuda.is_available() else "cpu"
            ),
            dec_max_pos=3,
        )
        w.finalize()

    rep = validate_session_handoff(sdir, expected_family="qwen4", expected_model_fingerprint=fp)
    assert rep["valid"] is True and rep["offset"] == T
    meta_t = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    with np.load(sdir / meta_t["state_file"], allow_pickle=False) as npz:
        assert npz["L01_hot_k"].dtype == np.uint16
        assert np.array_equal(npz["L01_hot_k"], k_bf16[:, :, T - 16 : T, :].view(torch.uint16).numpy())
        assert np.array_equal(npz["L00_s0"], ssm_bf16.view(torch.uint16).numpy())
        assert np.array_equal(npz["L01__dec_pos"], np.array([0, 1, 2, 3], dtype=np.int32))


def test_qwen4_handoff_writer_matches_mlx_save_and_loads_in_mlx(tmp_path: Path) -> None:
    """Cross-engine bit-exact parity against MLX save_qwen4_session & load_qwen4_session (runs when MLX is installed)."""
    mx = pytest.importorskip("mlx.core")
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        close_qwen4_cache,
        load_qwen4_session,
        save_qwen4_session,
    )

    G, D, Di, r = 2, 32, 16, 4
    n_blks = 68  # 1 complete 64-block super-box + 4 tail blocks
    T_cold = n_blks * r
    hot_w = 16
    fp = compute_model_fingerprint({"arch": "qwen4_moe", "cross_engine": True})

    mx.random.seed(2727)
    k_all = mx.random.normal((1, G, T_cold, D)).astype(mx.bfloat16)
    v_all = mx.random.normal((1, G, T_cold, D)).astype(mx.bfloat16)
    bk_cold = mx.random.normal((1, n_blks, Di)).astype(mx.float16)
    # Hot window overlaps the trailing hot_w tokens of T_cold (exact prefill_qwen4_layerwise_l4 semantics)
    k_hot = k_all[:, :, T_cold - hot_w : T_cold, :]
    v_hot = v_all[:, :, T_cold - hot_w : T_cold, :]
    mx.eval(k_all, v_all, bk_cold, k_hot, v_hot)

    ref_dir = tmp_path / "mlx_ref"
    c = HorizonQwen4LayerCache(
        n_kv_heads=G,
        head_dim=D,
        idx_dim=Di,
        compress_ratio=r,
        disk_path=tmp_path / "mlx_live",
        hot_window=hot_w,
        async_prefetch=False,
    )
    try:
        c.append_blocks(k_all, v_all, bk_cold)
        c.update_hot(k_hot, v_hot, T_cold)
        c.offset = T_cold
        save_qwen4_session([c], ref_dir, model_id="example/qwen4-cross", model_fingerprint=fp)
    finally:
        close_qwen4_cache([c])

    # Export identical tensors via zero-MLX Qwen4HandoffWriter (default refresh_interval=16 matches MLX!)
    cand_dir = tmp_path / "writer_cand"
    k_all_u16 = np.array(k_all.view(mx.uint16), copy=True)
    v_all_u16 = np.array(v_all.view(mx.uint16), copy=True)
    bk_cold_np = np.array(bk_cold, copy=True)

    with Qwen4HandoffWriter(
        cand_dir, num_layers=1, model_id="example/qwen4-cross", model_fingerprint=fp
    ) as w:
        w.configure_full_attn_layer(
            0, n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r, sbox_size=64, hot_window=hot_w, async_prefetch=False
        )
        w.write_full_attn_layer_from_kv(0, (k_all_u16, "bfloat16"), (v_all_u16, "bfloat16"), bk_cold_np)
        w.finalize()

    cmp = compare_session_handoff(cand_dir, ref_dir, expected_family="qwen4", expected_model_fingerprint=fp, strict=True)
    assert cmp["exact_match"] is True
    assert cmp["cold_files_compared"] == 3
    assert cmp["hot_max_abs_diff"] == 0.0

    # Assert refresh scheduling metadata parity between MLX and Qwen4HandoffWriter
    ref_l0 = json.loads((ref_dir / "meta.json").read_text(encoding="utf-8"))["layers"][0]
    cand_l0 = json.loads((cand_dir / "meta.json").read_text(encoding="utf-8"))["layers"][0]
    for field in ("offset", "hot_start", "refresh_interval", "refresh_phase", "flush_phase"):
        assert cand_l0[field] == ref_l0[field]

    # Reload foreign-written session directly in MLX load_qwen4_session
    loaded = load_qwen4_session(cand_dir, expected_model_fingerprint=fp)
    try:
        assert len(loaded) == 1
        assert loaded[0].offset == T_cold
        assert loaded[0].n_blocks == n_blks
        assert loaded[0].n_sboxes == 1
        assert loaded[0].refresh_interval == ref_l0["refresh_interval"]
    finally:
        close_qwen4_cache(loaded)
