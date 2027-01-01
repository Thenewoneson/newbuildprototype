"""Adversarial security & correctness tests for HorizonKV L4 AES-256-GCM AEAD encryption.

Covers:
  1. `horizonkv.crypto` primitives (HKDF subkey isolation, AEAD tamper/splice/swap/rollback,
     manifest HMAC, blob AEAD, refcounted crypto-shredding).
  2. `TorchHorizonMLACache` & `TorchHorizonMLASession` encrypted NVMe parity (sync + async),
     zero plaintext on disk, out-of-band NVMe file tampering, downgrade refusal, ephemeral
     fail-closed save, concurrent resumed delta nonce isolation, truncate anti-rollback,
     in-place delta re-save, and key rotation.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest

try:
    import torch
    from horizonkv.torch_mla import (
        TorchHorizonMLACache,
        TorchHorizonMLASession,
        wrap_hf_deepseek_mla,
    )
except ImportError:  # pragma: no cover - optional on Apple Silicon MLX-only CI
    torch = None  # type: ignore[assignment]
    TorchHorizonMLACache = None  # type: ignore[assignment]
    TorchHorizonMLASession = None  # type: ignore[assignment]
    wrap_hf_deepseek_mla = None  # type: ignore[assignment]

_needs_torch = pytest.mark.skipif(torch is None, reason="Optional PyTorch dependency not installed")

from horizonkv.crypto import (
    L4_HEADER_BYTES,
    L4_KEY_BYTES,
    L4IntegrityError,
    L4SessionCipher,
    L4ShreddedError,
    generate_l4_key,
    key_from_env,
    normalize_l4_key,
)


# ---------------------------------------------------------------------------
# 1. Core crypto primitive & threat-model tests
# ---------------------------------------------------------------------------


def test_key_generation_normalization_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    k = generate_l4_key()
    assert isinstance(k, bytearray)
    assert len(k) == L4_KEY_BYTES

    k_bytes = bytes(k)
    assert bytes(normalize_l4_key(k)) == k_bytes
    assert bytes(normalize_l4_key(k_bytes)) == k_bytes
    assert bytes(normalize_l4_key(memoryview(k))) == k_bytes
    assert bytes(normalize_l4_key(k_bytes.hex())) == k_bytes
    assert bytes(normalize_l4_key("hex:" + k_bytes.hex())) == k_bytes

    import base64

    b64 = base64.urlsafe_b64encode(k_bytes).decode("ascii").rstrip("=")
    assert bytes(normalize_l4_key(b64)) == k_bytes
    assert bytes(normalize_l4_key("b64:" + b64)) == k_bytes
    assert bytes(normalize_l4_key("base64:" + b64)) == k_bytes

    with pytest.raises(ValueError):
        normalize_l4_key(b"too-short")
    with pytest.raises(ValueError):
        normalize_l4_key("abcd")

    monkeypatch.setenv("TEST_HKV_KEY", k_bytes.hex())
    assert bytes(key_from_env("TEST_HKV_KEY")) == k_bytes
    monkeypatch.delenv("TEST_HKV_KEY")
    with pytest.raises(ValueError):
        key_from_env("TEST_HKV_KEY")


def test_record_aead_tamper_swap_splice_and_selected_decrypt() -> None:
    key = generate_l4_key()
    sc1 = L4SessionCipher(master_key=key)
    sc2 = L4SessionCipher(master_key=key)  # same key, fresh random salt
    try:
        lc0 = sc1.for_layer(0)
        lc1 = sc1.for_layer(1)
        lc0_other_sess = sc2.for_layer(0)

        rec_sz = 128
        pt = b"".join(bytes([i + 1]) * rec_sz for i in range(6))
        enc = lc0.encrypt_records("blk", 0, pt, rec_sz)
        disk_sz = rec_sz + L4_HEADER_BYTES
        assert len(enc) == 6 * disk_sz
        # Plaintext patterns must not survive on disk
        assert (b"\x01" * 32) not in enc
        assert (b"\x02" * 32) not in enc

        # Exact full & gap-bridged selective decryption
        assert lc0.decrypt_records("blk", 0, enc, rec_sz) == pt
        sel = lc0.decrypt_selected_records("blk", 0, enc, rec_sz, [1, 4, 5])
        assert sel == pt[rec_sz : 2 * rec_sz] + pt[4 * rec_sz : 6 * rec_sz]

        # 1. 1-bit flip in ciphertext -> L4IntegrityError
        bad_ct = bytearray(enc)
        bad_ct[4 + 17] ^= 0x01
        with pytest.raises(L4IntegrityError):
            lc0.decrypt_records("blk", 0, bytes(bad_ct), rec_sz)

        # 2. 1-bit flip in 16-byte GCM tag (trailing 16 bytes) -> L4IntegrityError
        bad_tag = bytearray(enc)
        bad_tag[disk_sz - 8] ^= 0x80
        with pytest.raises(L4IntegrityError):
            lc0.decrypt_records("blk", 0, bytes(bad_tag), rec_sz)

        # 3. 1-bit flip in epoch header -> L4IntegrityError
        bad_ep = bytearray(enc)
        bad_ep[3] ^= 0x01
        with pytest.raises(L4IntegrityError):
            lc0.decrypt_records("blk", 0, bytes(bad_ep), rec_sz)

        # 4. Position swap (record 0 placed at record 1) -> L4IntegrityError
        swapped = enc[disk_sz : 2 * disk_sz] + enc[:disk_sz] + enc[2 * disk_sz :]
        with pytest.raises(L4IntegrityError):
            lc0.decrypt_records("blk", 0, swapped, rec_sz)

        # 5. Cross-layer splice -> L4IntegrityError
        with pytest.raises(L4IntegrityError):
            lc1.decrypt_records("blk", 0, enc, rec_sz)

        # 6. Cross-kind splice ("blk" fed as "box") -> L4IntegrityError
        with pytest.raises(L4IntegrityError):
            lc0.decrypt_records("box", 0, enc, rec_sz)

        # 7. Cross-session splice (same master key, different session_salt) -> L4IntegrityError
        with pytest.raises(L4IntegrityError):
            lc0_other_sess.decrypt_records("blk", 0, enc, rec_sz)

        # 8. Truncated ciphertext -> L4IntegrityError
        with pytest.raises(L4IntegrityError):
            lc0.decrypt_records("blk", 0, enc[:-3], rec_sz)
    finally:
        sc1.release()
        sc2.release()


def test_epoch_bump_anti_rollback_and_state_roundtrip() -> None:
    sc = L4SessionCipher(master_key=generate_l4_key())
    try:
        lc = sc.for_layer(0)
        rec_sz = 64
        r0 = b"A" * rec_sz
        r1_old = b"B" * rec_sz
        r1_new = b"C" * rec_sz

        enc0 = lc.encrypt_records("blk", 0, r0, rec_sz)
        enc1_old = lc.encrypt_records("blk", 1, r1_old, rec_sz)

        # Simulate truncate(1) + rewrite at idx=1
        lc.bump_epoch("blk", from_idx=1)
        enc1_new = lc.encrypt_records("blk", 1, r1_new, rec_sz)
        assert enc1_new != enc1_old

        # Record 0 (written before truncation point) still authenticates at epoch 0
        assert lc.decrypt_records("blk", 0, enc0 + enc1_new, rec_sz) == r0 + r1_new

        # Replaying old epoch-0 record 1 MUST fail closed with L4IntegrityError!
        with pytest.raises(L4IntegrityError, match="Rollback"):
            lc.decrypt_records("blk", 0, enc0 + enc1_old, rec_sz)

        # State export/restore preserves rollback protection across sessions
        state = lc.export_state()
        lc_restored = L4SessionCipher(
            master_key=bytes(sc._master_key), session_salt=sc.session_salt
        ).for_layer(0)
        try:
            lc_restored.restore_state(state)
            assert lc_restored.decrypt_records("blk", 0, enc0 + enc1_new, rec_sz) == r0 + r1_new
            with pytest.raises(L4IntegrityError, match="Rollback"):
                lc_restored.decrypt_records("blk", 0, enc0 + enc1_old, rec_sz)
        finally:
            lc_restored.session.release()
    finally:
        sc.release()


def test_refcounted_crypto_shredding_and_manifest_mac() -> None:
    sc = L4SessionCipher()  # ephemeral
    assert sc.ephemeral is True
    lc = sc.for_layer(0)
    _ = lc.encrypt_records("blk", 0, b"X" * 64, 64)
    master_ref = sc._master_key
    subkey_refs = [buf for buf, _ in sc._subkeys.values()]
    assert any(b != 0 for b in master_ref)
    assert all(any(b != 0 for b in sb) for sb in subkey_refs)

    sc.retain()
    sc.release()  # refcount 2 -> 1: still alive
    assert not sc.is_shredded
    assert any(b != 0 for b in master_ref)

    sc.release()  # refcount 1 -> 0: shredded immediately!
    assert sc.is_shredded
    assert all(b == 0 for b in master_ref)
    assert all(all(b == 0 for b in sb) for sb in subkey_refs)
    with pytest.raises(L4ShreddedError):
        lc.encrypt_records("blk", 0, b"Y" * 64, 64)
    with pytest.raises(L4ShreddedError):
        sc.encrypt_blob("state", b"hello")

    # Manifest MAC + blob AEAD
    k1 = generate_l4_key()
    k2 = generate_l4_key()
    ps = L4SessionCipher(master_key=k1)
    try:
        meta = ps.make_metadata()
        payload = b'{"n_blocks":42}'
        mac = ps.sign_manifest(payload)
        blob = ps.encrypt_blob("hot_state", b"secret-tensor-bytes")

        ps2 = L4SessionCipher.from_metadata(meta, k1)
        try:
            ps2.verify_manifest(payload, mac)
            assert ps2.decrypt_blob("hot_state", blob) == b"secret-tensor-bytes"
            with pytest.raises(L4IntegrityError):
                ps2.verify_manifest(b'{"n_blocks":41}', mac)
            with pytest.raises(L4IntegrityError):
                ps2.decrypt_blob("other_kind", blob)
            bad_blob = bytearray(blob)
            bad_blob[-1] ^= 0x01
            with pytest.raises(L4IntegrityError):
                ps2.decrypt_blob("hot_state", bytes(bad_blob))
        finally:
            ps2.release()

        with pytest.raises(L4IntegrityError):
            L4SessionCipher.from_metadata(meta, k2)
    finally:
        ps.release()


# ---------------------------------------------------------------------------
# 2. End-to-end TorchHorizonMLACache & TorchHorizonMLASession encrypted tests
# ---------------------------------------------------------------------------


def _make_deterministic_latents(n: int, d_c: int = 32, d_pe: int = 16, seed: int = 7) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator().manual_seed(seed)
    c = torch.randn((n, d_c), generator=g, dtype=torch.float32)
    pe = torch.randn((n, d_pe), generator=g, dtype=torch.float32)
    return c, pe


@_needs_torch
def test_torch_mla_encrypted_vs_plaintext_exact_parity_and_no_disk_plaintext(tmp_path: Path) -> None:
    d_c, d_pe = 32, 16
    key = generate_l4_key()
    plain = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=4,
        hot_window=16,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "plain_l0",
        box_block_size=8,
        box_top_blocks=4,
        top_tokens=16,
        k_per_query=4,
        refresh_interval=4,
        async_prefetch=True,
        encrypt_l4=False,
    )
    enc = TorchHorizonMLACache(
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=4,
        hot_window=16,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "enc_l0",
        box_block_size=8,
        box_top_blocks=4,
        top_tokens=16,
        k_per_query=4,
        refresh_interval=4,
        async_prefetch=True,
        encrypt_l4=True,
        encryption_key=key,
    )
    try:
        assert enc.encrypt_l4 is True
        assert enc.stats()["encrypt_l4"] is True
        # Deliberate constant/structured payload to check plaintext never leaks to disk
        c_const = torch.full((128, d_c), 7.5, dtype=torch.float32)
        pe_const = torch.full((128, d_pe), -3.25, dtype=torch.float32)
        c_rand, pe_rand = _make_deterministic_latents(128, d_c, d_pe, seed=11)
        c_all = torch.cat([c_const, c_rand], dim=0)
        pe_all = torch.cat([pe_const, pe_rand], dim=0)

        plain.update(c_all, pe_all)
        enc.update(c_all, pe_all)
        plain.flush()
        enc.flush()

        # Verify encrypted files are larger by exact L4_HEADER_BYTES per block and hold zero plaintext runs
        assert enc._n_blocks == plain._n_blocks and enc._n_blocks > 0
        assert enc.blk_disk_bytes() == plain.blk_disk_bytes() + enc._n_blocks * L4_HEADER_BYTES
        assert enc.box_disk_bytes() == plain.box_disk_bytes() + enc._n_blocks * L4_HEADER_BYTES

        raw_plain_blk = Path(f"{tmp_path / 'plain_l0'}.mla.blk").read_bytes()
        raw_enc_blk = Path(f"{tmp_path / 'enc_l0'}.mla.blk").read_bytes()
        # Constant +127 int8 blocks appear in plaintext file, MUST NOT appear in encrypted file
        assert (b"\x7f" * 32) in raw_plain_blk
        assert (b"\x7f" * 32) not in raw_enc_blk

        # Exact numerical parity on compute_box_upper_bounds + query_cold + sync/async decode loop
        q_abs = torch.randn((4, 1, d_c), generator=torch.Generator().manual_seed(99))
        q_pe = torch.randn((4, 1, d_pe), generator=torch.Generator().manual_seed(100))

        ub_p = plain.compute_box_upper_bounds(q_abs[:, 0], q_pe[:, 0])
        ub_e = enc.compute_box_upper_bounds(q_abs[:, 0], q_pe[:, 0])
        np.testing.assert_allclose(ub_e, ub_p, rtol=0.0, atol=0.0)

        cp, pep, posp = plain.query_cold(q_abs, q_pe, return_positions=True)
        ce, pee, pose = enc.query_cold(q_abs, q_pe, return_positions=True)
        assert torch.equal(ce, cp)
        assert torch.equal(pee, pep)
        assert torch.equal(pose, posp)
        assert enc.last_query_stats["nvme_box_bytes_read"] > plain.last_query_stats["nvme_box_bytes_read"]

        # Exercise multi-step decode triggering async background prefetch on encrypted NVMe
        for step in range(12):
            qs = torch.randn((4, 1, d_c), generator=torch.Generator().manual_seed(200 + step))
            qps = torch.randn((4, 1, d_pe), generator=torch.Generator().manual_seed(300 + step))
            kc_p, kpe_p, kpos_p = plain.fetch_active_latents(qs, qps, return_positions=True)
            kc_e, kpe_e, kpos_e = enc.fetch_active_latents(qs, qps, return_positions=True)
            assert torch.equal(kc_e, kc_p)
            assert torch.equal(kpe_e, kpe_p)
            assert torch.equal(kpos_e, kpos_p)
            tok_c = torch.randn((1, d_c), generator=torch.Generator().manual_seed(400 + step))
            tok_pe = torch.randn((1, d_pe), generator=torch.Generator().manual_seed(500 + step))
            plain.update(tok_c, tok_pe)
            enc.update(tok_c, tok_pe)
        assert enc._async_prefetch_hits >= 1
    finally:
        plain.close()
        enc.close()


@_needs_torch
def test_torch_mla_ephemeral_fail_closed_and_shred_on_close(tmp_path: Path) -> None:
    # Single-layer ephemeral cache
    c = TorchHorizonMLACache(
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        sink=4,
        hot_window=8,
        device="cpu",
        dtype=torch.float32,
        disk_path=tmp_path / "eph_single",
        box_block_size=8,
        encrypt_l4=True,
    )
    sc = c._session_cipher
    assert sc is not None and sc.ephemeral is True
    master_ref = sc._master_key
    c_in, pe_in = _make_deterministic_latents(64, 16, 8)
    c.update(c_in, pe_in)

    # Ephemeral save without persistent key MUST fail closed
    with pytest.raises(ValueError, match="ephemeral"):
        c.save_session(tmp_path / "should_fail")

    # Closing ephemeral cache MUST deterministically crypto-shred key in RAM
    c.close()
    assert sc.is_shredded is True
    assert all(b == 0 for b in master_ref)

    # Multi-layer ephemeral session refcounting: closing session MUST shred shared cipher
    sess = TorchHorizonMLASession(
        num_layers=3,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        sink=4,
        hot_window=8,
        device="cpu",
        dtype=torch.float32,
        disk_dir=tmp_path / "eph_multi",
        box_block_size=8,
        encrypt_l4=True,
    )
    msc = sess[0]._session_cipher
    assert msc is not None and msc._refcount == 3
    m_master = msc._master_key
    for lyr in sess:
        lyr.update(c_in, pe_in)
    with pytest.raises(ValueError, match="ephemeral"):
        sess.save_session(tmp_path / "should_fail_multi")
    sess.close()
    assert msc.is_shredded is True
    assert all(b == 0 for b in m_master)


@_needs_torch
def test_torch_mla_persistent_save_load_tamper_downgrade_and_concurrent_deltas(tmp_path: Path) -> None:
    key1 = generate_l4_key()
    key2 = generate_l4_key()
    sdir1 = tmp_path / "sess_v1"
    sdir2 = tmp_path / "sess_v2"
    d_c, d_pe = 32, 16

    sess = TorchHorizonMLASession(
        num_layers=2,
        kv_lora_rank=d_c,
        qk_rope_head_dim=d_pe,
        sink=4,
        hot_window=16,
        device="cpu",
        dtype=torch.float32,
        disk_dir=sdir1,
        box_block_size=8,
        box_top_blocks=4,
        top_tokens=16,
        k_per_query=4,
        encrypt_l4=True,
        encryption_key=key1,
    )
    c_in, pe_in = _make_deterministic_latents(160, d_c, d_pe, seed=42)
    for lyr in sess:
        lyr.update(c_in, pe_in)
    # Trigger truncate() + re-append before save to exercise persisted epoch_floors!
    sess.truncate(84)
    c_rew, pe_rew = _make_deterministic_latents(80, d_c, d_pe, seed=43)
    for lyr in sess:
        lyr.update(c_rew, pe_rew)

    q_abs = torch.randn((4, 1, d_c), generator=torch.Generator().manual_seed(77))
    q_pe = torch.randn((4, 1, d_pe), generator=torch.Generator().manual_seed(78))
    ref_out = [lyr.query_cold(q_abs, q_pe, return_positions=True) for lyr in sess]

    sess.save_session(sdir1)
    assert (sdir1 / "hot_state.pt.enc").exists()
    assert not (sdir1 / "hot_state.pt").exists()
    sess.close()

    # 1. Fail-closed without key or with wrong key
    with pytest.raises(L4IntegrityError):
        TorchHorizonMLASession.load_session(sdir1)
    with pytest.raises(L4IntegrityError):
        TorchHorizonMLASession.load_session(sdir1, encryption_key=key2)

    # 2. Exact cold-resume parity
    resumed_a = TorchHorizonMLASession.load_session(sdir1, encryption_key=key1)
    resumed_b = TorchHorizonMLASession.load_session(sdir1, encryption_key=key1)
    try:
        for li, lyr in enumerate(resumed_a):
            got = lyr.query_cold(q_abs, q_pe, return_positions=True)
            assert torch.equal(got[0], ref_out[li][0])
            assert torch.equal(got[1], ref_out[li][1])
            assert torch.equal(got[2], ref_out[li][2])

        # 3. Concurrent resumed sessions appending DIFFERENT tokens get independent ephemeral delta keys!
        c_a, pe_a = _make_deterministic_latents(48, d_c, d_pe, seed=101)
        c_b, pe_b = _make_deterministic_latents(48, d_c, d_pe, seed=202)
        for lyr in resumed_a:
            lyr.update(c_a, pe_a)
        for lyr in resumed_b:
            lyr.update(c_b, pe_b)

        assert resumed_a[0]._delta_session_cipher is not None
        assert resumed_b[0]._delta_session_cipher is not None
        assert resumed_a[0]._delta_session_cipher.session_salt != resumed_b[0]._delta_session_cipher.session_salt
        assert resumed_a[0]._delta_session_cipher.session_salt != resumed_a[0]._session_cipher.session_salt

        # Both query across base + delta seamlessly
        qa_out = resumed_a[0].query_cold(q_abs, q_pe, return_positions=True)
        qb_out = resumed_b[0].query_cold(q_abs, q_pe, return_positions=True)

        # Save resumed_a (with delta!) under rotated key2 to sdir2, AND resumed_b in-place over sdir1!
        resumed_a.save_session(sdir2, encryption_key=key2)
        resumed_b.save_session(sdir1)
    finally:
        resumed_a.close()
        resumed_b.close()

    # Key rotation check on sdir2
    with pytest.raises(L4IntegrityError):
        TorchHorizonMLASession.load_session(sdir2, encryption_key=key1)
    reloaded_a = TorchHorizonMLASession.load_session(sdir2, encryption_key=key2)
    reloaded_b = TorchHorizonMLASession.load_session(sdir1, encryption_key=key1)
    try:
        got_a = reloaded_a[0].query_cold(q_abs, q_pe, return_positions=True)
        got_b = reloaded_b[0].query_cold(q_abs, q_pe, return_positions=True)
        assert torch.equal(got_a[0], qa_out[0])
        assert torch.equal(got_b[0], qb_out[0])
    finally:
        reloaded_a.close()
        reloaded_b.close()

    # 4. Out-of-band NVMe disk tampering attacks (every single one MUST fail closed!)
    # 4a. Manifest edit (1 field altered in session_meta.json) -> L4IntegrityError
    meta_p = sdir2 / "session_meta.json"
    orig_meta_text = meta_p.read_text(encoding="utf-8")
    tampered_meta = json.loads(orig_meta_text)
    tampered_meta["total_tokens"] = 999999
    meta_p.write_text(json.dumps(tampered_meta, indent=2), encoding="utf-8")
    with pytest.raises(L4IntegrityError, match="manifest"):
        TorchHorizonMLASession.load_session(sdir2, encryption_key=key2)
    meta_p.write_text(orig_meta_text, encoding="utf-8")

    # 4b. hot_state.pt.enc 1-bit flip -> L4IntegrityError
    hot_p = sdir2 / "hot_state.pt.enc"
    orig_hot = hot_p.read_bytes()
    bad_hot = bytearray(orig_hot)
    bad_hot[-5] ^= 0x01
    hot_p.write_bytes(bytes(bad_hot))
    with pytest.raises(L4IntegrityError):
        TorchHorizonMLASession.load_session(sdir2, encryption_key=key2)
    hot_p.write_bytes(orig_hot)

    # 4c. Cross-layer file swap (layer_000.mla.box <-> layer_001.mla.box) -> L4IntegrityError
    b0_p = sdir2 / "layer_000.mla.box"
    b1_p = sdir2 / "layer_001.mla.box"
    b0_orig, b1_orig = b0_p.read_bytes(), b1_p.read_bytes()
    b0_p.write_bytes(b1_orig)
    s_swap = TorchHorizonMLASession.load_session(sdir2, encryption_key=key2)
    try:
        with pytest.raises(L4IntegrityError):
            s_swap[0].query_cold(q_abs, q_pe)
    finally:
        s_swap.close()
        b0_p.write_bytes(b0_orig)

    # 4d. 1-bit flip inside layer_000.mla.blk -> L4IntegrityError
    blk0_p = sdir2 / "layer_000.mla.blk"
    blk0_orig = blk0_p.read_bytes()
    blk0_bad = bytearray(blk0_orig)
    blk0_bad[30] ^= 0x04
    blk0_p.write_bytes(bytes(blk0_bad))
    s_flip = TorchHorizonMLASession.load_session(sdir2, encryption_key=key2)
    try:
        with pytest.raises(L4IntegrityError):
            # Force reading block 0 directly
            s_flip[0]._read_blocks_disk(np.array([0], dtype=np.int32))
    finally:
        s_flip.close()
        blk0_p.write_bytes(blk0_orig)

    # 4e. Plaintext session downgrade guard: passing encryption_key to plaintext session fails closed!
    plain_dir = tmp_path / "plain_sess"
    ps = TorchHorizonMLASession(
        num_layers=1, kv_lora_rank=d_c, qk_rope_head_dim=d_pe, sink=4, hot_window=8,
        device="cpu", dtype=torch.float32, disk_dir=plain_dir, box_block_size=8,
    )
    ps[0].update(c_in[:32], pe_in[:32])
    ps.save_session(plain_dir)
    ps.close()
    with pytest.raises(L4IntegrityError, match="unencrypted"):
        TorchHorizonMLASession.load_session(plain_dir, encryption_key=key1)


def test_cli_and_sitehook_encrypt_l4_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    from horizonkv.cli import build_parser, build_wrap_env
    from horizonkv.sitehook.sitecustomize import _parse_attach_kwargs

    parser = build_parser()
    args = parser.parse_args(["run", "some/model", "-p", "hi", "--nvme-dir", "/tmp/x", "--encrypt-l4"])
    assert args.encrypt_l4 is True
    assert args.encryption_key_env is None

    args_k = parser.parse_args(
        ["serve", "some/model", "--nvme-dir", "/tmp/x", "--encryption-key-env", "MY_HKV_KEY"]
    )
    assert args_k.encryption_key_env == "MY_HKV_KEY"

    env1 = build_wrap_env(nvme_dir="/tmp/x", encrypt_l4=True, base_env={})
    assert env1["HKV_ENCRYPT_L4"] == "1"
    assert "HKV_L4_KEY_ENV" not in env1

    env2 = build_wrap_env(nvme_dir="/tmp/x", encryption_key_env="MY_HKV_KEY", base_env={})
    assert env2["HKV_ENCRYPT_L4"] == "1"
    assert env2["HKV_L4_KEY_ENV"] == "MY_HKV_KEY"

    key_hex = bytes(generate_l4_key()).hex()
    monkeypatch.setenv("HKV_ENCRYPT_L4", "1")
    monkeypatch.setenv("HKV_L4_KEY_ENV", "MY_HKV_KEY")
    monkeypatch.setenv("MY_HKV_KEY", key_hex)
    kw = _parse_attach_kwargs()
    assert kw["encrypt_l4"] is True
    assert bytes(kw["encryption_key"]) == bytes.fromhex(key_hex)


# ---------------------------------------------------------------------------
# 3. End-to-end Apple Silicon MLX encrypted NVMe tests (Qwen4, MLA, GQA)
# ---------------------------------------------------------------------------


def test_mlx_qwen4_encrypted_parity_snapshot_deepcopy_save_load_tamper_shred(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    import copy

    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        load_qwen4_session,
        save_qwen4_session,
    )

    key1 = generate_l4_key()
    key2 = generate_l4_key()
    G, r, D, Di = 2, 4, 16, 8

    plain = HorizonQwen4LayerCache(
        n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
        disk_path=tmp_path / "plain_L0", hot_window=32, refresh_interval=8,
        dtype=mx.float32, encrypt_l4=False,
    )
    enc = HorizonQwen4LayerCache(
        n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
        disk_path=tmp_path / "enc_L0", hot_window=32, refresh_interval=8,
        dtype=mx.float32, encrypt_l4=True, encryption_key=key1,
    )
    try:
        rng = np.random.default_rng(123)
        nb = 70  # > 64 so 1 full Super-Box + 6 tail blocks
        k_blk = mx.array(rng.standard_normal((1, G, nb * r, D)).astype(np.float32))
        v_blk = mx.array(rng.standard_normal((1, G, nb * r, D)).astype(np.float32))
        idx_blk = mx.array(rng.standard_normal((1, nb, Di)).astype(np.float32))
        plain.append_blocks(k_blk, v_blk, idx_blk)
        enc.append_blocks(k_blk, v_blk, idx_blk)
        plain.update_hot(k_blk[:, :, -32:, :], v_blk[:, :, -32:, :], nb * r)
        enc.update_hot(k_blk[:, :, -32:, :], v_blk[:, :, -32:, :], nb * r)
        plain.offset = enc.offset = nb * r

        assert enc.encrypt_l4 is True
        assert enc.disk_bytes() > plain.disk_bytes()

        # Gap-bridged selective decrypt parity (gaps of 2..4 blocks trigger decrypt_selected_records!)
        sel_ids = np.array([0, 3, 4, 9, 15, 22, 40, 41, 65, 69], dtype=np.int32)
        kp, vp = plain.read_kv_blocks(sel_ids)
        ke, ve = enc.read_kv_blocks(sel_ids)
        mx.eval(kp, vp, ke, ve)
        np.testing.assert_array_equal(np.array(ke), np.array(kp))
        np.testing.assert_array_equal(np.array(ve), np.array(vp))
        np.testing.assert_array_equal(enc.read_idx_range(0, nb)["bk"], plain.read_idx_range(0, nb)["bk"])
        np.testing.assert_array_equal(enc.read_sbox_range(0, 1)["bmax"], plain.read_sbox_range(0, 1)["bmax"])

        # Snapshot retains cipher so closing parent doesn't break snapshot, AND deepcopy gets fresh salt
        snap = enc.snapshot()
        fork = copy.deepcopy(enc)
        try:
            assert fork._session_cipher is not None
            assert fork._session_cipher.session_salt != enc._session_cipher.session_salt
            kf, vf = fork.read_kv_blocks(sel_ids)
            mx.eval(kf, vf)
            np.testing.assert_array_equal(np.array(kf), np.array(kp))

            # Append 70 extra blocks into snapshot overlay (crossing sbox boundary 128!) & verify idx + save!
            k_ov = mx.array(rng.standard_normal((1, G, 70 * r, D)).astype(np.float32))
            v_ov = mx.array(rng.standard_normal((1, G, 70 * r, D)).astype(np.float32))
            i_ov = mx.array(rng.standard_normal((1, 70, Di)).astype(np.float32))
            snap_p = plain.snapshot()
            try:
                snap_p.append_blocks(k_ov, v_ov, i_ov)
                snap_p.offset += 70 * r
                snap.append_blocks(k_ov, v_ov, i_ov)
                snap.offset += 70 * r
                assert snap.n_blocks == 140 and snap.n_sboxes == 2
                np.testing.assert_array_equal(snap.read_idx_range(0, 140)["bk"], snap_p.read_idx_range(0, 140)["bk"])
                sb_rec_e, _ = snap.read_idx_sboxes(np.array([0, 1], dtype=np.int32))
                sb_rec_p, _ = snap_p.read_idx_sboxes(np.array([0, 1], dtype=np.int32))
                np.testing.assert_array_equal(sb_rec_e["bk"], sb_rec_p["bk"])
            finally:
                snap_p.close()

            sdir = tmp_path / "qwen4_saved"
            save_qwen4_session([snap], sdir, model_id="test-qwen4")
            assert (sdir / "state.npz.enc").exists() and not (sdir / "state.npz").exists()

            # Load fail-closed checks
            with pytest.raises(L4IntegrityError):
                load_qwen4_session(sdir)
            with pytest.raises(L4IntegrityError):
                load_qwen4_session(sdir, encryption_key=key2)

            reloaded = load_qwen4_session(sdir, encryption_key=key1)
            try:
                kr, vr = reloaded[0].read_kv_blocks(np.array([0, 69, 139], dtype=np.int32))
                ks, vs = snap.read_kv_blocks(np.array([0, 69, 139], dtype=np.int32))
                mx.eval(kr, vr, ks, vs)
                np.testing.assert_array_equal(np.array(kr), np.array(ks))
                np.testing.assert_array_equal(np.array(vr), np.array(vs))
                np.testing.assert_array_equal(reloaded[0].read_idx_range(0, 140)["bk"], snap.read_idx_range(0, 140)["bk"])
            finally:
                reloaded[0].close()

            # Out-of-band 1-bit .kv tamper MUST fail closed
            kv_p = sdir / "L00.kv"
            orig_kv = kv_p.read_bytes()
            bad_kv = bytearray(orig_kv)
            bad_kv[25] ^= 0x01
            kv_p.write_bytes(bytes(bad_kv))
            bad_r = load_qwen4_session(sdir, encryption_key=key1)
            try:
                with pytest.raises(L4IntegrityError):
                    bad_r[0].read_kv_blocks(np.array([0], dtype=np.int32))
            finally:
                bad_r[0].close()
                kv_p.write_bytes(orig_kv)
        finally:
            fork.close()
            snap.close()
    finally:
        plain.close()
        sc_ref = enc._session_cipher
        master_ref = sc_ref._master_key
        enc.close()
        assert sc_ref.is_shredded is True
        assert all(b == 0 for b in master_ref)

    # Ephemeral Qwen4 cache refuses save_qwen4_session without explicit key
    eph = HorizonQwen4LayerCache(
        n_kv_heads=G, head_dim=D, idx_dim=Di, compress_ratio=r,
        disk_path=tmp_path / "eph_q4", encrypt_l4=True,
    )
    try:
        with pytest.raises(ValueError, match="ephemeral"):
            save_qwen4_session([eph], tmp_path / "eph_q4_save")
    finally:
        eph.close()


def test_mlx_mla_and_gqa_encrypted_nvme_roundtrip_and_tamper(tmp_path: Path) -> None:
    mx = pytest.importorskip("mlx.core")
    import copy

    from horizonkv.gqa_cache import HorizonGQACache
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session

    key = generate_l4_key()
    rng = np.random.default_rng(55)

    # 1. MLX HorizonMLACache encrypted save/load/tamper/shred
    mla_plain = HorizonMLACache(
        kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=16,
        disk_path=tmp_path / "mla_p", box_block_size=8, dtype=mx.float32,
    )
    mla_enc = HorizonMLACache(
        kv_lora_rank=32, qk_rope_head_dim=16, sink=4, hot_window=16,
        disk_path=tmp_path / "mla_e", box_block_size=8, dtype=mx.float32,
        encrypt_l4=True, encryption_key=key,
    )
    try:
        c_in = mx.array(rng.standard_normal((96, 32)).astype(np.float32))
        pe_in = mx.array(rng.standard_normal((96, 16)).astype(np.float32))
        mla_plain.update(c_in, pe_in)
        mla_enc.update(c_in, pe_in)
        q_abs = mx.array(rng.standard_normal((4, 1, 32)).astype(np.float32))
        q_pe = mx.array(rng.standard_normal((4, 1, 16)).astype(np.float32))

        cp, pep = mla_plain.query_cold(q_abs, q_pe)
        ce, pee = mla_enc.query_cold(q_abs, q_pe)
        mx.eval(cp, pep, ce, pee)
        np.testing.assert_array_equal(np.array(ce), np.array(cp))
        np.testing.assert_array_equal(np.array(pee), np.array(pep))

        # Deepcopy gets fresh salt & matches
        mla_fork = copy.deepcopy(mla_enc)
        try:
            assert mla_fork._session_cipher.session_salt != mla_enc._session_cipher.session_salt
            cf, pef = mla_fork.query_cold(q_abs, q_pe)
            mx.eval(cf, pef)
            np.testing.assert_array_equal(np.array(cf), np.array(cp))
        finally:
            mla_fork.close()

        # Save + reload + tamper check
        sdir = tmp_path / "mla_saved"
        save_mla_session([mla_enc], sdir)
        assert (sdir / "state.npz.enc").exists() and not (sdir / "state.npz").exists()
        with pytest.raises(L4IntegrityError):
            load_mla_session(sdir)
        loaded = load_mla_session(sdir, encryption_key=key)
        try:
            cl, pel = loaded[0].query_cold(q_abs, q_pe)
            mx.eval(cl, pel)
            np.testing.assert_array_equal(np.array(cl), np.array(cp))
        finally:
            loaded[0].close()

        # 1-bit tamper on saved .mla.blk fails closed
        blk_p = sdir / "nvme" / "L00.mla.blk"
        orig_blk = blk_p.read_bytes()
        bad_blk = bytearray(orig_blk)
        bad_blk[22] ^= 0x02
        blk_p.write_bytes(bytes(bad_blk))
        loaded_bad = load_mla_session(sdir, encryption_key=key)
        try:
            with pytest.raises(L4IntegrityError):
                loaded_bad[0]._read_blocks_disk(np.array([0], dtype=np.int32))
        finally:
            loaded_bad[0].close()
            blk_p.write_bytes(orig_blk)
    finally:
        mla_plain.close()
        msc = mla_enc._session_cipher
        mla_enc.close()
        assert msc.is_shredded is True

    # 2. MLX GroupL4Archive + HorizonGQACache encrypted NVMe + deepcopy + tamper + shred
    gqa_enc = HorizonGQACache(
        n_q=4, n_kv=2, head_dim=32, layer_idx=0, hot_window=16, k_ep=16,
        l4_mask=[True, True], disk_dir=tmp_path / "gqa_e", box_block_size=8,
        state_dtype=mx.float32, encrypt_l4=True, encryption_key=key,
    )
    try:
        arch = gqa_enc.layer_state.l4_archives[0]
        assert arch is not None and arch.encrypt_l4 is True
        k_i8 = rng.integers(-127, 127, size=(32, 32), dtype=np.int8)
        v_i8 = rng.integers(-127, 127, size=(32, 32), dtype=np.int8)
        ks = np.full((32,), 0.05, dtype=np.float16)
        vs = np.full((32,), 0.05, dtype=np.float16)
        pos = np.arange(32, dtype=np.int32)
        arch.append_evicted(k_i8, v_i8, ks, vs, pos)
        assert arch.all_positions() == set(range(32))

        # 1-bit disk tamper fails closed
        orig_g = arch._blk_file.read_bytes()
        bad_g = bytearray(orig_g)
        bad_g[24] ^= 0x10
        arch._blk_file.write_bytes(bytes(bad_g))
        with pytest.raises(L4IntegrityError):
            arch.all_positions()
        arch._blk_file.write_bytes(orig_g)
        assert arch.all_positions() == set(range(32))
    finally:
        gsc = gqa_enc.layer_state.l4_archives[0]._session_cipher
        gqa_enc.close()
        assert gsc.is_shredded is True


# ---------------------------------------------------------------------------
# 4. Global GCM Nonce Uniqueness & Adversarial Pre-Release Audit Regressions
# ---------------------------------------------------------------------------


class _NonceAuditorAEAD:
    """Wraps OpenSSL AESGCM and fails immediately if any (subkey, nonce) pair is ever reused."""

    def __init__(self, inner, subkey_bytes: bytes, seen: set[tuple[bytes, bytes]]) -> None:
        self._inner = inner
        self._sk = subkey_bytes
        self._seen = seen

    def encrypt(self, nonce: bytes, data, associated_data):
        pair = (self._sk, bytes(nonce))
        assert pair not in self._seen, f"CATASTROPHIC GCM NONCE REUSE DETECTED (nonce={nonce.hex()})"
        self._seen.add(pair)
        return self._inner.encrypt(nonce, data, associated_data)

    def decrypt(self, nonce: bytes, data, associated_data):
        return self._inner.decrypt(nonce, data, associated_data)


def test_crypto_input_validation_and_namespace_hardening() -> None:
    import base64

    k_bytes = bytes(generate_l4_key())
    b64 = base64.urlsafe_b64encode(k_bytes).decode("ascii").rstrip("=")
    # Malformed base64 with garbage punctuation MUST be rejected
    with pytest.raises(ValueError):
        normalize_l4_key("!!!" + b64[:10] + "   ***" + b64[10:] + "@@@")
    with pytest.raises(ValueError):
        normalize_l4_key("b64:" + b64[:8] + "???" + b64[8:])

    sc = L4SessionCipher(master_key=k_bytes)
    try:
        # Negative layer indices collide with reserved session-level (-1) HKDF namespace
        with pytest.raises(ValueError):
            sc.for_layer(-1)
        lc = sc.for_layer(0)
        # bump_epoch rejects negative from_idx and covers idx_page in default fallback
        with pytest.raises(ValueError):
            lc.bump_epoch("kv", from_idx=-1)
        lc.bump_epoch(None, from_idx=0)
        st = lc.export_state()
        assert "idx_page" in st["epochs"] and st["epochs"]["idx_page"] == 1

        # from_metadata rejects non-dict, bad salt len, bad header_bytes, bad key_check
        with pytest.raises(L4IntegrityError):
            L4SessionCipher.from_metadata("not-a-dict", k_bytes)  # type: ignore[arg-type]
        meta = sc.make_metadata()
        bad_salt = dict(meta, session_salt_hex="deadbeef")
        with pytest.raises(L4IntegrityError):
            L4SessionCipher.from_metadata(bad_salt, k_bytes)
        bad_hb = dict(meta, header_bytes=99)
        with pytest.raises(L4IntegrityError):
            L4SessionCipher.from_metadata(bad_hb, k_bytes)
        bad_kc = dict(meta, key_check_hex="00" * 16)
        with pytest.raises(L4IntegrityError):
            L4SessionCipher.from_metadata(bad_kc, k_bytes)
    finally:
        sc.shred()


def test_cli_sitehook_attach_and_engine_fail_closed_security(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from horizonkv.cli import build_tf_command, build_wrap_env, main as cli_main
    from horizonkv.sitehook import sitecustomize

    # build_wrap_env must scrub inherited HKV_L4_KEY_ENV when encryption_key_env=None
    env_no_enc = build_wrap_env(
        nvme_dir=str(tmp_path),
        encrypt_l4=False,
        encryption_key_env=None,
        base_env={"HKV_L4_KEY_ENV": "LEAKED_KEY", "HKV_ENCRYPT_L4": "1"},
    )
    assert "HKV_L4_KEY_ENV" not in env_no_enc
    assert "HKV_ENCRYPT_L4" not in env_no_enc

    # hkv tf rejects --encrypt* flags fail-closed (TensorFold has no encryption)
    with pytest.raises(ValueError, match="not supported"):
        build_tf_command(bin_name="mlx_tf", nvme_dir=tmp_path, extra_args=["--encrypt-l4"])
    assert cli_main(["tf", "--encrypt-l4"]) == 2
    assert cli_main(["tf", "--encryption-key-env", "MY_KEY"]) == 2

    # sitecustomize fails closed when encryption is requested (even with HKV_QUIET=1!) and scrubs key env
    monkeypatch.setenv("HKV_ENCRYPT_L4", "1")
    monkeypatch.setenv("HKV_QUIET", "1")
    monkeypatch.setenv("HKV_L4_KEY_ENV", "MISSING_KEY_VAR_XYZ")
    wrapped = sitecustomize._wrap_load_fn(lambda: (object(), None))
    with pytest.raises(ValueError, match="not set"):
        wrapped()

    k_hex = generate_l4_key().hex()
    monkeypatch.setenv("TEMP_HKV_KEY_TEST", k_hex)
    monkeypatch.setenv("HKV_L4_KEY_ENV", "TEMP_HKV_KEY_TEST")
    monkeypatch.setenv("HKV_NVME_DIR", str(tmp_path))
    kw = sitecustomize._parse_attach_kwargs()
    assert kw["encrypt_l4"] is True and bytes(kw["encryption_key"]) == bytes.fromhex(k_hex)
    assert "TEMP_HKV_KEY_TEST" not in os.environ  # scrubbed so child subprocesses don't inherit key!

    # attach(..., nvme_dir=None, encrypt_l4=True) fails closed (RAM mode is not encrypted)
    import importlib

    pytest.importorskip("mlx.core")
    attach_mod = importlib.import_module("horizonkv.attach")
    from palimpsest.mlx_x0.engine import L4Config, X0Config, X0LayerState, make_default_layer_params

    class _DummyModel:
        pass

    monkeypatch.setattr(attach_mod, "detect_architecture", lambda _m: "qwen4")
    with pytest.raises(ValueError, match="requires `nvme_dir"):
        attach_mod.attach(_DummyModel(), nvme_dir=None, encrypt_l4=True)

    # X0LayerState refuses encrypt_l4=True when L4 is disabled (e.g. l2_bits != 8)
    bad_cfg = X0Config(
        w_per_layer=[16],
        k_ep_per_layer=[[16]],
        k_hh_per_layer=[[0]],
        sink=4,
        l2_bits=4,
        l4_cfg=L4Config(enabled=True, disk_dir=tmp_path / "l4", encrypt_l4=True),
    )
    with pytest.raises(ValueError, match="L4 archive is disabled"):
        X0LayerState(
            params=make_default_layer_params(1, 2, 1, 32)[0],
            n_q=2,
            n_kv=1,
            d_h=32,
            W=16,
            K_ep=[16],
            K_hh=[0],
            cfg=bad_cfg,
            l4_mask=[True],
            layer_idx=0,
        )


@_needs_torch
def test_global_nonce_uniqueness_torch_single_layer_and_hot_state_swap(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_nonces: set[tuple[bytes, bytes]] = set()
    orig_get_aead = L4SessionCipher._get_aead

    def _audited_get_aead(self, layer_idx: int, kind: str):
        aead = orig_get_aead(self, layer_idx, kind)
        sk = bytes(self._subkeys[(int(layer_idx), str(kind))][0])
        return _NonceAuditorAEAD(aead, sk, seen_nonces)

    monkeypatch.setattr(L4SessionCipher, "_get_aead", _audited_get_aead)

    key = generate_l4_key()
    rng = np.random.default_rng(77)
    sdir = tmp_path / "torch_multi"
    sess = TorchHorizonMLASession(
        num_layers=2,
        kv_lora_rank=16,
        qk_rope_head_dim=8,
        sink=4,
        hot_window=8,
        device="cpu",
        dtype=torch.float32,
        disk_dir=sdir,
        box_block_size=4,
        encrypt_l4=True,
        encryption_key=key,
    )
    try:
        for li in range(2):
            c_t = torch.from_numpy(rng.standard_normal((1, 40, 16)).astype(np.float32))
            pe_t = torch.from_numpy(rng.standard_normal((1, 40, 8)).astype(np.float32))
            sess[li].update(c_t, pe_t)
        sess.save_session(sdir)

        # P0-2: saving layer 1 single-layer into a multi-layer dir MUST raise ValueError (zero layer-0 nonce reuse!)
        with pytest.raises(ValueError, match="multi_layer"):
            sess[1].save_session(sdir)

        # Saving layer 1 into its own dedicated directory succeeds cleanly with zero nonce reuse
        ded_dir = tmp_path / "torch_single_l1"
        sess[1].save_session(ded_dir)
        l1_reloaded = TorchHorizonMLACache.load_session(ded_dir, device="cpu", encryption_key=key)
        try:
            assert l1_reloaded.offset == 40
            assert l1_reloaded._layer_cipher.layer_idx == 1
        finally:
            l1_reloaded.close()

        # P0-3(b): after in-place multi-layer save, live layers are frozen read-only so truncate() cannot corrupt disk!
        blk0_before = (sdir / "layer_000.mla.blk").read_bytes()
        sess[0].truncate(16)
        assert (sdir / "layer_000.mla.blk").read_bytes() == blk0_before

        # P1-1: Hot-state swap between two in-place saves MUST fail closed with L4IntegrityError!
        s1_dir = tmp_path / "hot_swap"
        c_sw = TorchHorizonMLACache(
            kv_lora_rank=16,
            qk_rope_head_dim=8,
            sink=4,
            hot_window=8,
            device="cpu",
            dtype=torch.float32,
            disk_path=s1_dir / "layer_000",
            box_block_size=4,
            encrypt_l4=True,
            encryption_key=key,
        )
        try:
            c_sw.update(
                torch.from_numpy(rng.standard_normal((1, 24, 16)).astype(np.float32)),
                torch.from_numpy(rng.standard_normal((1, 24, 8)).astype(np.float32)),
            )
            c_sw.save_session(s1_dir)
            meta_t1 = json.loads((s1_dir / "session_meta.json").read_text())
            hot_p1 = s1_dir / meta_t1["hot_state_file"]
            hot_t1 = hot_p1.read_bytes()

            # Advance hot window only (no new full cold blocks) and save T2
            c_sw.update(
                torch.from_numpy(rng.standard_normal((1, 2, 16)).astype(np.float32)),
                torch.from_numpy(rng.standard_normal((1, 2, 8)).astype(np.float32)),
            )
            c_sw.save_session(s1_dir)
            meta_t2 = json.loads((s1_dir / "session_meta.json").read_text())
            hot_p2 = s1_dir / meta_t2["hot_state_file"]
            hot_t2 = hot_p2.read_bytes()
            assert hot_t1 != hot_t2

            # Attacker swaps T1's hot_state.pt.enc into T2's active hot_state_file -> MUST fail closed!
            hot_p2.write_bytes(hot_t1)
            with pytest.raises(L4IntegrityError):
                TorchHorizonMLACache.load_session(s1_dir, device="cpu", encryption_key=key)
            hot_p2.write_bytes(hot_t2)

            # require_encryption=True rejects plaintext session even without passing encryption_key
            plain_dir = tmp_path / "plain_torch"
            cp = TorchHorizonMLACache(
                kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=8,
                device="cpu", dtype=torch.float32, disk_path=plain_dir / "layer_000", box_block_size=4,
            )
            try:
                cp.update(
                    torch.from_numpy(rng.standard_normal((1, 20, 16)).astype(np.float32)),
                    torch.from_numpy(rng.standard_normal((1, 20, 8)).astype(np.float32)),
                )
                cp.save_session(plain_dir)
            finally:
                cp.close()
            with pytest.raises(L4IntegrityError):
                TorchHorizonMLACache.load_session(plain_dir, device="cpu", require_encryption=True)

            # Path traversal in unencrypted manifest rejected
            m_p = plain_dir / "session_meta.json"
            m_obj = json.loads(m_p.read_text())
            m_obj["layer"]["blk_file"] = "../escape.mla.blk"
            m_p.write_text(json.dumps(m_obj))
            with pytest.raises(ValueError, match="escapes"):
                TorchHorizonMLACache.load_session(plain_dir, device="cpu")
        finally:
            c_sw.close()
    finally:
        sess.close()
    assert len(seen_nonces) > 0


def test_global_nonce_uniqueness_mlx_mla_qwen4_and_gqa_audit_regressions(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mx = pytest.importorskip("mlx.core")
    import copy

    from horizonkv.gqa_cache import HorizonGQACache
    from horizonkv.mla import HorizonMLACache, load_mla_session, save_mla_session
    from palimpsest.mlx_x0.qwen4_hkv import (
        HorizonQwen4LayerCache,
        load_qwen4_session,
        save_qwen4_session,
    )

    seen_nonces: set[tuple[bytes, bytes]] = set()
    orig_get_aead = L4SessionCipher._get_aead

    def _audited_get_aead(self, layer_idx: int, kind: str):
        aead = orig_get_aead(self, layer_idx, kind)
        sk = bytes(self._subkeys[(int(layer_idx), str(kind))][0])
        return _NonceAuditorAEAD(aead, sk, seen_nonces)

    monkeypatch.setattr(L4SessionCipher, "_get_aead", _audited_get_aead)

    rng = np.random.default_rng(101)
    key = generate_l4_key()

    # --- A. MLX MLA P0-1 / P1-4 / P0-6: dual concurrent resume + different appends + truncate + deepcopy + downgrade ---
    mla_dir = tmp_path / "mla_session"
    c_mla = HorizonMLACache(
        kv_lora_rank=16, qk_rope_head_dim=8, sink=4, hot_window=8,
        disk_path=mla_dir / "nvme" / "L00", box_block_size=4,
        dtype=mx.float32, encrypt_l4=True, encryption_key=key, unlink_on_close=True,
    )
    try:
        c_mla.update(
            mx.array(rng.standard_normal((1, 40, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, 40, 8)).astype(np.float32)),
        )
        # In-place save into same dir MUST NOT unlink persisted files on close!
        save_mla_session([c_mla], mla_dir)
    finally:
        c_mla.close()
    assert (mla_dir / "nvme" / "L00.mla.blk").exists()
    orig_blk = (mla_dir / "nvme" / "L00.mla.blk").read_bytes()
    orig_box = (mla_dir / "nvme" / "L00.mla.box").read_bytes()

    # Load TWO handles A and B simultaneously, append DIFFERENT continuations -> ZERO nonce reuse, immutable base!
    la = load_mla_session(mla_dir, encryption_key=key)[0]
    lb = load_mla_session(mla_dir, encryption_key=key)[0]
    try:
        la.update(
            mx.array(rng.standard_normal((1, 16, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, 16, 8)).astype(np.float32)),
        )
        lb.update(
            mx.array(rng.standard_normal((1, 16, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, 16, 8)).astype(np.float32)),
        )
        assert (mla_dir / "nvme" / "L00.mla.blk").read_bytes() == orig_blk
        assert (mla_dir / "nvme" / "L00.mla.box").read_bytes() == orig_box

        # Truncate below base_n_blocks + append new blocks -> base STILL untouched & ZERO nonce reuse!
        la.truncate(20)
        assert (mla_dir / "nvme" / "L00.mla.blk").read_bytes() == orig_blk
        la.update(
            mx.array(rng.standard_normal((1, 20, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, 20, 8)).astype(np.float32)),
        )
        # Deepcopy of resumed encrypted MLA preserves persistent key & places fork outside session_dir
        la_fork = copy.deepcopy(la)
        try:
            assert la_fork._session_cipher.ephemeral is False
            assert la_fork._blk_file.parent != mla_dir / "nvme"
            resave_dir = tmp_path / "mla_resaved"
            save_mla_session([la_fork], resave_dir)
            rld = load_mla_session(resave_dir, encryption_key=key)[0]
            try:
                assert rld.offset == la.offset
            finally:
                rld.close()
        finally:
            la_fork.close()
    finally:
        la.close()
        lb.close()

    # --- B. MLX Qwen4 P1-3 (snapshot retain fail safety) + .idx_page/.sbox/state/meta tamper + require_encryption ---
    q4_src = tmp_path / "q4_live"
    q4 = HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4,
        disk_path=q4_src / "L00", hot_window=8, refresh_interval=8,
        dtype=mx.float32, encrypt_l4=True, encryption_key=key,
    )
    try:
        nb = 70  # > 64 so at least 1 full 16 KiB .idx_page + 1 .sbox + 6 tail blocks exist!
        q4.append_blocks(
            mx.array(rng.standard_normal((1, 2, nb * 4, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, 2, nb * 4, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, nb, 8)).astype(np.float32)),
        )
        q4.offset = nb * 4

        # Deepcopy preserves persistent key
        q4_dc = copy.deepcopy(q4)
        try:
            assert q4_dc._session_cipher.ephemeral is False
        finally:
            q4_dc.close()

        q4_saved = tmp_path / "q4_saved"
        save_qwen4_session([q4], q4_saved)

        # Tamper .idx page, .sbox, state.npz.enc, meta.json, key_check_hex -> ALL raise L4IntegrityError!
        for rel_name, mode in [
            ("L00.idx", "idx"),
            ("L00.sbox", "sbox"),
            ("state.npz.enc", "load"),
            ("meta.json", "meta_mac"),
            ("meta.json", "key_check"),
        ]:
            fp = q4_saved / rel_name
            orig = fp.read_bytes()
            try:
                if mode == "meta_mac":
                    d = json.loads(orig.decode("utf-8"))
                    d["layers"][0]["offset"] = 999999
                    fp.write_text(json.dumps(d))
                elif mode == "key_check":
                    d = json.loads(orig.decode("utf-8"))
                    d["encryption"]["key_check_hex"] = "00" * 16
                    fp.write_text(json.dumps(d))
                else:
                    b = bytearray(orig)
                    b[min(24, len(b) - 1)] ^= 0x04
                    fp.write_bytes(bytes(b))
                if mode in ("load", "meta_mac", "key_check"):
                    with pytest.raises(L4IntegrityError):
                        load_qwen4_session(q4_saved, encryption_key=key)
                else:
                    r_bad = load_qwen4_session(q4_saved, encryption_key=key)
                    try:
                        with pytest.raises(L4IntegrityError):
                            if mode == "idx":
                                r_bad[0].read_idx_range(0, 64)
                            else:
                                r_bad[0].read_sbox_range(0, 1)
                    finally:
                        r_bad[0].close()
            finally:
                fp.write_bytes(orig)

        # P1-3: if cipher is already shredded before snapshot(), snapshot() raises WITHOUT closing/unlinking parent FDs!
        q4._session_cipher.shred()
        with pytest.raises(L4ShreddedError):
            q4.snapshot()
        assert q4._kv_fd >= 0 and q4._kv_file.exists()
        assert os.fstat(q4._kv_fd).st_size > 0
    finally:
        q4.close()

    # Plaintext Qwen4 session rejected by require_encryption=True & path traversal rejected
    q4_pl = HorizonQwen4LayerCache(
        n_kv_heads=2, head_dim=16, idx_dim=8, compress_ratio=4,
        disk_path=tmp_path / "q4_pl_live" / "L00", hot_window=8, dtype=mx.float32,
    )
    q4_pl_saved = tmp_path / "q4_pl_saved"
    try:
        q4_pl.append_blocks(
            mx.array(rng.standard_normal((1, 2, 16, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, 2, 16, 16)).astype(np.float32)),
            mx.array(rng.standard_normal((1, 4, 8)).astype(np.float32)),
        )
        q4_pl.offset = 16
        save_qwen4_session([q4_pl], q4_pl_saved)
    finally:
        q4_pl.close()
    with pytest.raises(L4IntegrityError):
        load_qwen4_session(q4_pl_saved, require_encryption=True)
    mp = q4_pl_saved / "meta.json"
    md = json.loads(mp.read_text())
    md["layers"][0]["rel_disk_prefix"] = "../escape_q4"
    mp.write_text(json.dumps(md))
    with pytest.raises(ValueError, match="escapes"):
        load_qwen4_session(q4_pl_saved)

    # --- C. MLX GQA GroupL4Archive: REAL copy.deepcopy + truncate() ftruncate + anti-rollback + key cleared from cfg ---
    gqa = HorizonGQACache(
        n_q=4, n_kv=2, head_dim=32, layer_idx=0, hot_window=16, k_ep=16,
        l4_mask=[True, True], disk_dir=tmp_path / "gqa_audit", box_block_size=8,
        state_dtype=mx.float32, encrypt_l4=True, encryption_key=key,
    )
    try:
        # Neon P1-1: raw encryption_key cleared from cfg after archive creation
        assert gqa.cfg.l4_cfg.encryption_key is None
        arch = gqa.layer_state.l4_archives[0]
        k_i8 = rng.integers(-127, 127, size=(32, 32), dtype=np.int8)
        v_i8 = rng.integers(-127, 127, size=(32, 32), dtype=np.int8)
        ks = np.full((32,), 0.05, dtype=np.float16)
        vs = np.full((32,), 0.05, dtype=np.float16)
        pos = np.arange(32, dtype=np.int32)
        arch.append_evicted(k_i8, v_i8, ks, vs, pos)
        old_blk_bytes = arch._blk_file.read_bytes()

        # REAL copy.deepcopy(gqa) with fresh salt & preserved persistent key!
        gqa_dc = copy.deepcopy(gqa)
        try:
            a_dc = gqa_dc.layer_state.l4_archives[0]
            assert a_dc._session_cipher.session_salt != arch._session_cipher.session_salt
            assert a_dc._session_cipher.ephemeral is False
            assert a_dc.all_positions() == set(range(32))
        finally:
            gqa_dc.close()

        # Opus P2-9: truncate() shrinks .blk/.box via ftruncate AND rejects old-epoch replay!
        arch.truncate(16)
        assert arch._blk_file.stat().st_size == 2 * arch._disk_blk_bytes
        arch.append_evicted(
            rng.integers(-127, 127, size=(16, 32), dtype=np.int8),
            rng.integers(-127, 127, size=(16, 32), dtype=np.int8),
            np.full((16,), 0.05, dtype=np.float16),
            np.full((16,), 0.05, dtype=np.float16),
            np.arange(16, 32, dtype=np.int32),
        )
        # Replay old epoch-0 block 2 back onto disk -> MUST fail closed with L4IntegrityError!
        cur_blk = bytearray(arch._blk_file.read_bytes())
        bsz = arch._disk_blk_bytes
        cur_blk[2 * bsz : 3 * bsz] = old_blk_bytes[2 * bsz : 3 * bsz]
        arch._blk_file.write_bytes(bytes(cur_blk))
        with pytest.raises(L4IntegrityError):
            arch.all_positions()
    finally:
        gqa.close()

    assert len(seen_nonces) > 0



