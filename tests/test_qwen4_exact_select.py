"""Exact Qwen4 QSAIndexer decode selection (`exact_select=True`): certified INT8 screen + fp16 rerank.

The selected set must equal the brute-force float32 top-k on random keys and on real dumped Qwen4 keys
(set `HKV_QSA_DUMP` to a directory with `L{n}_pooled.bin`, `L{n}_q.bin`, `L{n}_qpos.bin` in bf16 / int32).
"""

from __future__ import annotations

import math
import os
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mlx", reason="Apple Silicon MLX backend not available on this platform")
import mlx.core as mx  # noqa: E402

from palimpsest.mlx_x0 import qwen4_hkv
from palimpsest.mlx_x0.qwen4_hkv import HorizonQwen4LayerCache, exact_index_bounds, exact_index_encode

DI = 128
INV_SQ = 1.0 / math.sqrt(DI)


def _brute_topk(q_f: np.ndarray, keys_f16: np.ndarray, n_comp: int, k: int) -> tuple[np.ndarray, np.ndarray]:
    kb = keys_f16[:n_comp].astype(np.float32)
    sc = np.maximum(q_f @ kb.T, np.float32(0.0)).sum(axis=0, dtype=np.float32) * np.float32(INV_SQ)
    top = np.argsort(-sc, kind="stable")[: min(k, n_comp)]
    return sc, top


def _structured_keys(rng: np.random.Generator, n: int) -> np.ndarray:
    """Low-rank + noise keys with a shared offset (real QSA keys have eff. rank ~60 and a common direction)."""
    basis = rng.standard_normal((48, DI))
    k = rng.standard_normal((n, 48)) @ basis * 0.15 + rng.standard_normal((n, DI)) * 0.05 + 0.3
    return k.astype(np.float16)


def _make_cache(tmp_path: Path, mode: str) -> HorizonQwen4LayerCache:
    from horizonkv.crypto import generate_l4_key

    return HorizonQwen4LayerCache(
        n_kv_heads=1,
        head_dim=8,
        idx_dim=DI,
        compress_ratio=4,
        disk_path=None if mode == "ram" else tmp_path / "L00",
        hot_window=16,
        refresh_interval=4,
        dtype=mx.float32,
        async_prefetch=False,
        encrypt_l4=mode == "enc",
        encryption_key=generate_l4_key() if mode == "enc" else None,
        exact_select=True,
    )


def _append(c: HorizonQwen4LayerCache, keys_f16: np.ndarray, chunk: int = 1000) -> None:
    for b0 in range(0, keys_f16.shape[0], chunk):
        kc = keys_f16[b0 : b0 + chunk]
        nb = kc.shape[0]
        kv = mx.zeros((1, c.n_kv_heads, nb * c.r, c.head_dim), dtype=mx.float32)
        c.append_blocks(kv, kv, mx.array(kc.astype(np.float32))[None])
        c.offset += nb * c.r


def _assert_exact(c: HorizonQwen4LayerCache, keys_f16: np.ndarray, q_f: np.ndarray, n_comp: int, k: int) -> int:
    tail = c._sbox_tail[: c._sbox_tail_n].copy()
    best, ids, n_surv = c.exact_select_topk(q_f, c.n_blocks, n_comp, k, INV_SQ, tail)
    sc, top = _brute_topk(q_f, keys_f16, n_comp, k)
    kth = sc[top[-1]]
    # Compare membership exactly using one score matrix. BLAS can round the
    # same dot product differently for the full matrix and the survivor slice.
    assert np.unique(ids).size == ids.size
    assert np.all((0 <= ids) & (ids < n_comp))
    np.testing.assert_array_equal(np.sort(sc[ids])[::-1], sc[top])
    np.testing.assert_allclose(best, sc[ids], rtol=1e-6, atol=1e-6)
    assert set(np.flatnonzero(sc[:n_comp] > kth).tolist()) <= set(ids.tolist())
    return n_surv


@pytest.mark.parametrize("n", [0, 4095, 4096, 4097, 8195])
def test_exact_index_bounds_contain_float32_score(n: int) -> None:
    rng = np.random.default_rng(3)
    keys = _structured_keys(rng, n)
    q = (rng.standard_normal((4, DI)) * 2.0).astype(np.float32)
    codes, scale, rho = exact_index_encode(keys)
    assert codes.dtype == np.int8 and scale.dtype == np.float16 and rho.dtype == np.float16
    k_t = codes.astype(np.float64) * scale.astype(np.float64)[:, None]
    assert np.all(np.linalg.norm(keys.astype(np.float64) - k_t, axis=-1) <= rho.astype(np.float64))
    lo, hi = exact_index_bounds(q, codes, scale, rho, INV_SQ)
    assert lo.shape == hi.shape == (n,)
    assert lo.dtype == hi.dtype == np.float64
    assert np.isfinite(lo).all() and np.isfinite(hi).all()
    sc, _ = _brute_topk(q, keys, keys.shape[0], 1)
    assert np.all(lo <= sc) and np.all(sc <= hi)
    if n > 4096:
        rows = slice(4094, 4098)
        local = exact_index_bounds(q, codes[rows], scale[rows], rho[rows], INV_SQ)
        np.testing.assert_allclose((lo[rows], hi[rows]), local, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize(
    "n, width, scales, radii",
    [(0, DI - 1, 0, 0), (4096, DI, 4097, 4096), (4096, DI, 4096, 4097)],
)
def test_exact_index_bounds_reject_misaligned_inputs(n: int, width: int, scales: int, radii: int) -> None:
    q = np.zeros((4, DI), dtype=np.float32)
    codes = np.zeros((n, width), dtype=np.int8)
    scale = np.ones(scales, dtype=np.float16)
    rho = np.zeros(radii, dtype=np.float16)
    with pytest.raises(ValueError):
        exact_index_bounds(q, codes, scale, rho, INV_SQ)


@pytest.mark.parametrize("mode", ["ram", "disk", "enc"])
@pytest.mark.parametrize("k", [64, 512])
def test_exact_select_equals_bruteforce_random(tmp_path: Path, mode: str, k: int) -> None:
    rng = np.random.default_rng(11 + k)
    n = 64 * 70 + 37  # > 64 Super-Boxes + partial tail (encrypted tail lives in RAM)
    keys = _structured_keys(rng, n)
    c = _make_cache(tmp_path, mode)
    try:
        _append(c, keys)
        assert c._xq_n == c.n_blocks == n
        if mode != "ram":
            assert c.host_bytes() >= n * (DI + 4), "host_bytes() must account for resident INT8 exact_select index"
        surv = []
        for qi in range(6):
            q = (rng.standard_normal((4, DI)) + keys[rng.integers(n)].astype(np.float32)).astype(np.float32)
            n_comp = n if qi % 2 == 0 else n - 1000
            surv.append(_assert_exact(c, keys, q, n_comp, k))
        assert min(surv) >= k and max(surv) < n  # the screen prunes something
    finally:
        c.close()
        assert c._xq_codes is None and c._xq_n == 0


def test_exact_select_prefetch_and_snapshot(tmp_path: Path) -> None:
    rng = np.random.default_rng(5)
    keys = _structured_keys(rng, 64 * 8 + 5)
    c = _make_cache(tmp_path, "disk")
    snap = None
    try:
        _append(c, keys)
        q = rng.standard_normal((4, DI)).astype(np.float32)
        _, u_blks, _, _, _, _ = c._prefetch_decode_blocks_cpu(
            q, c.offset - 1, c.n_blocks, c.n_sboxes, c._sbox_tail[: c._sbox_tail_n].copy(), 4, 64, INV_SQ
        )
        _, top = _brute_topk(q, keys, keys.shape[0], 64)
        assert set(top.tolist()) <= set(u_blks.tolist())
        snap = c.snapshot()
        more = _structured_keys(rng, 300)
        _append(snap, more)
        _append(c, more[::-1].copy())
        _assert_exact(snap, np.concatenate([keys, more]), q, snap.n_blocks, 64)
        _assert_exact(c, np.concatenate([keys, more[::-1]]), q, c.n_blocks, 64)
        c._xq_n = 100  # lost index tail (resumed session) is rebuilt from .idx
        c.ensure_exact_index()
        _assert_exact(c, np.concatenate([keys, more[::-1]]), q, c.n_blocks, 64)
    finally:
        if snap is not None:
            snap.close()
        c.close()


def _load_dump(layer: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    d = Path(os.environ.get("HKV_QSA_DUMP", ""))
    if not (d / f"L{layer}_pooled.bin").exists():
        pytest.skip("HKV_QSA_DUMP not set (real Qwen4 QSA key dump)")

    def bf16(p: Path) -> np.ndarray:
        return (np.fromfile(p, dtype=np.uint16).astype(np.uint32) << 16).view(np.float32)

    keys = bf16(d / f"L{layer}_pooled.bin").reshape(-1, DI).astype(np.float16)
    qs = bf16(d / f"L{layer}_q.bin").reshape(-1, 4, DI)
    pos = np.fromfile(d / f"L{layer}_qpos.bin", dtype=np.int32)
    return keys, qs, pos


def _real_parity_misses(tmp_path: Path, layer: int, k: int) -> tuple[int, float]:
    keys, qs, pos = _load_dump(layer)
    c = _make_cache(tmp_path, "disk")
    misses, surv = 0, []
    try:
        _append(c, keys, chunk=4096)
        for q, p in zip(qs, pos):
            n_comp = min((int(p) + 1) // 4, keys.shape[0])
            tail = c._sbox_tail[: c._sbox_tail_n].copy()
            _, ids, n_surv = c.exact_select_topk(q, c.n_blocks, n_comp, k, INV_SQ, tail)
            sc, top = _brute_topk(q, keys, n_comp, k)
            # misses = keys scoring strictly above the weakest selected key that were not selected, plus score drift
            kth = sc[top[-1]]
            misses += int(np.sum(sc > kth)) - int(np.sum(sc[ids] > kth)) + int(np.sum(sc[ids] < kth))
            surv.append(n_surv / n_comp)
    finally:
        c.close()
    return misses, float(np.mean(surv))


@pytest.mark.parametrize("layer", [3, 23, 39])
@pytest.mark.parametrize("k", [64, 512])
def test_exact_select_equals_bruteforce_real_qwen4_keys(tmp_path: Path, layer: int, k: int) -> None:
    misses, mean_surv = _real_parity_misses(tmp_path, layer, k)
    print(f"real L{layer} k={k}: misses={misses} mean survivors={mean_surv:.4f}")
    assert misses == 0
    assert mean_surv < 0.15


def test_planted_rho_zero_loses_true_topk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Planted fault: rho = 0 (bounds without the quantization term) must lose true top-k keys on real keys.

    Real keys leave ~2x slack (rho / 2 still selects exactly); a modest understatement is caught by
    test_exact_index_bounds_contain_float32_score, which checks rho >= ||k - k~|| per key.
    """
    orig = qwen4_hkv.exact_index_encode

    def bad_encode(keys: np.ndarray):
        codes, scale, rho = orig(keys)
        return codes, scale, np.zeros_like(rho)

    monkeypatch.setattr(qwen4_hkv, "exact_index_encode", bad_encode)
    misses, _ = _real_parity_misses(tmp_path, 23, 512)
    print(f"planted rho=0 L23 k=512: misses={misses}")
    assert misses > 0
