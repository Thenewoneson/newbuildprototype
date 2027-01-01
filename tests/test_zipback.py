"""Unit tests for ZipBack write-back lossless BF16 LUT-12 host tiering."""

from __future__ import annotations

import numpy as np
import pytest

from horizonkv.zipback import (
    LUT12Codec,
    ZipBackHostTier,
    pack_bf16_tensor_lut12,
    unpack_bf16_tensor_lut12,
)


def _float32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    return (np.asarray(x, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def test_lut12_exhaustive_65536_bit_patterns() -> None:
    """Every single uint16 BF16 pattern (+/-0, subnormals, normals, Inf, NaN) round-trips bit-exact."""
    rng = np.random.default_rng(20261229)
    cal = _float32_to_bf16_u16(rng.normal(0.0, 0.02, size=8192))
    codec = LUT12Codec.calibrate(cal)

    all_u16 = np.arange(65536, dtype=np.uint16)
    packed_tiles = 0
    fallback_tiles = 0
    for start in range(0, 65536, 256):
        tile = all_u16[start : start + 256]
        is_comp, payload = codec.pack(tile)
        if is_comp:
            packed_tiles += 1
        else:
            fallback_tiles += 1
        rec = codec.unpack(is_comp, payload, tile.size, tile.shape)
        assert np.array_equal(rec, tile)
    assert packed_tiles > 0 and fallback_tiles > 0

    lut_exps = [int(e) for e in codec.lut16[:15] if int(e) != 0]
    eligible = [0x0000, 0x8000]  # +0.0 and -0.0
    for e in lut_exps:
        for sign in (0, 1):
            for mant in range(128):
                eligible.append((sign << 15) | (e << 7) | mant)
    elig_arr = np.array(eligible, dtype=np.uint16)
    is_comp, payload = codec.pack(elig_arr)
    assert is_comp is True
    assert len(payload) == ((elig_arr.size + 1) // 2) * 3
    rec = codec.unpack(is_comp, payload, elig_arr.size, elig_arr.shape)
    assert np.array_equal(rec, elig_arr)

    specials = np.array([0x0001, 0x007F, 0x8001, 0x7F80, 0xFF80, 0x7FC0, 0x7FFF, 0xFFFF], dtype=np.uint16)
    for val in specials:
        blk = np.array([0x0000, val, 0x8000, val], dtype=np.uint16)
        is_comp, payload = codec.pack(blk)
        assert is_comp is False
        rec = codec.unpack(is_comp, payload, blk.size, blk.shape)
        assert np.array_equal(rec, blk)


def test_lut12_odd_lengths_shapes_and_validation() -> None:
    lut = np.zeros(16, dtype=np.uint8)
    lut[:4] = [120, 121, 122, 123]
    codec = LUT12Codec(lut)

    vals = np.array([((i & 1) << 15) | (int(lut[i % 4]) << 7) | (i % 128) for i in range(105)], dtype=np.uint16)
    vals[0] = 0x0000
    vals[-1] = 0x8000
    shaped = vals.reshape(3, 5, 7)
    is_comp, payload = codec.pack(shaped)
    assert is_comp is True
    rec = codec.unpack(is_comp, payload, shaped.size, shaped.shape)
    assert rec.shape == (3, 5, 7)
    assert np.array_equal(rec, shaped)

    is_comp, payload = codec.pack(np.empty((0,), dtype=np.uint16))
    assert is_comp is False and payload == b""
    assert codec.unpack(False, b"", 0, (0,)).shape == (0,)

    bad_lut = np.zeros(16, dtype=np.uint8)
    bad_lut[15] = 127
    with pytest.raises(ValueError, match="reserved"):
        LUT12Codec(bad_lut)
    with pytest.raises(ValueError, match="length"):
        codec.unpack(True, b"short", 10)
    with pytest.raises(ValueError, match="shape"):
        codec.unpack(True, payload, 105, (3, 5, 8))


def test_zipback_host_tier_writeback_savings_and_exact_recall() -> None:
    """Verify write-back reduces host RAM and host writes with 0 bit mismatches on realistic BF16."""
    rng = np.random.default_rng(20261228)
    n_blocks = 512
    block_elems = 1024  # 8 tokens x 128 dim = 2 KiB BF16 per block
    hot_cap = 128

    blocks = _float32_to_bf16_u16(rng.normal(0.0, 0.02, size=(n_blocks, block_elems)))
    codec = LUT12Codec.calibrate(blocks[:64])
    tier = ZipBackHostTier(hot_cap=hot_cap, codec=codec)

    for b in range(n_blocks):
        tier.put(b, blocks[b])

    st = tier.stats()
    assert st.hot_blocks == hot_cap
    assert st.host_blocks == n_blocks - hot_cap
    assert st.host_writes == n_blocks - hot_cap
    assert st.compressed_blocks > 250
    wt_bytes = n_blocks * block_elems * 2
    assert wt_bytes / st.host_bytes > 1.55
    assert st.host_compression_ratio > 1.22

    for b in range(n_blocks):
        got = tier.get(b, promote=False)
        assert got is not None
        assert np.array_equal(got, blocks[b])

    writes_before = tier.stats().host_writes
    promoted = tier.get(0, promote=True)
    assert promoted is not None and np.array_equal(promoted, blocks[0])
    assert tier.stats().host_writes == writes_before + 1

    updated = blocks[0] ^ np.uint16(1)
    tier.put(0, updated)
    assert tier.stats().host_writes == writes_before + 1
    assert np.array_equal(tier.get(0, promote=False), updated)

    assert tier.delete(0) is True
    assert 0 not in tier
    assert tier.get(0) is None

    flushed = tier.flush()
    assert flushed == hot_cap - 1
    assert tier.stats().hot_blocks == 0
    assert tier.stats().host_blocks == n_blocks - 1


def test_zipback_auto_calibration_on_eviction() -> None:
    rng = np.random.default_rng(7)
    blocks = _float32_to_bf16_u16(rng.normal(0.0, 0.02, size=(64, 512)))
    tier = ZipBackHostTier(hot_cap=8, codec=None, auto_calibrate_blocks=8)
    assert tier.codec is None
    for i in range(64):
        tier.put(f"blk-{i}", blocks[i])
    assert tier.codec is not None
    assert tier.stats().compressed_blocks > 30
    for i in range(64):
        got = tier.get(f"blk-{i}", promote=False)
        assert got is not None and np.array_equal(got, blocks[i])


def test_zipback_torch_bf16_roundtrip() -> None:
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(42)
    t = (torch.randn((16, 128), generator=g) * 0.02).to(torch.bfloat16)
    codec = LUT12Codec.calibrate(t.view(torch.uint16).numpy())
    is_comp, payload, shape = pack_bf16_tensor_lut12(t, codec)
    assert is_comp is True
    rec = unpack_bf16_tensor_lut12(is_comp, payload, shape, codec)
    assert rec.dtype == torch.bfloat16
    assert torch.equal(rec.view(torch.uint16), t.view(torch.uint16))
