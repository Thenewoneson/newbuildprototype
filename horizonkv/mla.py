"""HorizonKV O(1)-VRAM & O(1)-Host-RAM Multi-Head Latent Attention (MLA) Engine.

Supports DeepSeek-V2, DeepSeek-V3, Kimi-K2, and any MLA model storing a single
compressed latent stream `(c_KV, k_pe)` per layer:
  - Strictly O(1) GPU VRAM: L0 attention sinks (`sink=16`, inspired by StreamingLLM,
    Xiao et al., ICLR 2024) + L1_hot chronological window (`hot_window=512`) in
    `bf16` (or configured dtype).
  - Strictly O(1) Host RAM (< 8 KiB, typically 0 B) paired with O(T) NVMe storage:
    spills cold `(c_KV, k_pe)` tokens into Darwin `F_NOCACHE` / Linux
    `POSIX_FADV_DONTNEED` NVMe Direct-I/O packed `B=16` token blocks (`int8` `c_KV` +
    `int8` `k_pe` + `fp16` scales + `i32` pos) paired with a compact exact
    `[floor(min), ceil(max)]` bounding-box index over `[c_KV, k_pe]` (building on
    min-max page bounding-box retrieval from Quest, Tang et al., ICML 2024, and
    ArkVale, Chen et al., NeurIPS 2024).
  - Exact absorbed-space attention (`q_nope_abs @ c_KV^T + q_pe @ k_pe^T`):
      1. Stage 1: Exact FP32 upper-bound box-bound pruning over `[c_KV, k_pe]` with
         Higham Cauchy-Schwarz float32 rounding margin (zero underestimation, zero
         RoPE phase loss).
      2. Coalesced (and QD=16 parallel) `os.pread` of selected `B=16` NVMe blocks.
      3. Stage 2: Exact `int8` top-K union in absorbed query space + `[-1..+4]`
         contiguous span expansion across block boundaries.
"""

from __future__ import annotations

import concurrent.futures
import copy
import fcntl
import hashlib
import hmac
import io
import json
import math
import os
import resource
import shutil
import sys
import tempfile
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from horizonkv._gen_gc import (
    SessionGenerationPin,
    extract_generation_name,
    reclaim_superseded_generations,
)

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48)
_IS_DARWIN = sys.platform == "darwin"
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_NOFILE_BUMPED = False
_NVME_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_NVME_POOL_LOCK = threading.Lock()
_LINUX_SYNC_INTERVAL_BYTES = 16 * 1024 * 1024
_FP16_MIN_POS = np.nextafter(np.float16(0.0), np.float16(1.0))  # 2^-24, exact normal float32
_FP16_MIN_POS_F = float(_FP16_MIN_POS)
_FP16_MAX_F = float(np.finfo(np.float16).max)

_DTYPE_TO_NAME: dict[mx.Dtype, str] = {
    mx.bfloat16: "bfloat16",
    mx.float16: "float16",
    mx.float32: "float32",
}
_NAME_TO_DTYPE: dict[str, mx.Dtype] = {v: k for k, v in _DTYPE_TO_NAME.items()}


def _dtype_to_str(dt: mx.Dtype) -> str:
    if dt in _DTYPE_TO_NAME:
        return _DTYPE_TO_NAME[dt]
    return str(dt).replace("mlx.core.", "")


def _str_to_dtype(name: str) -> mx.Dtype:
    if name in _NAME_TO_DTYPE:
        return _NAME_TO_DTYPE[name]
    dt = getattr(mx, name, None)
    if dt is not None:
        return dt
    raise ValueError(f"Unsupported MLX dtype name: {name!r}")


def _mx_to_lossless_np(arr: mx.array) -> tuple[np.ndarray, str]:
    """Serialize MLX array losslessly to numpy (storing bfloat16 as exact raw uint16 bits)."""
    mx.eval(arr)
    if arr.dtype == mx.bfloat16:
        return np.array(arr.view(mx.uint16), dtype=np.uint16), "bfloat16_u16"
    if arr.dtype == mx.float16:
        return np.array(arr, dtype=np.float16), "float16"
    if arr.dtype == mx.float32:
        return np.array(arr, dtype=np.float32), "float32"
    return np.array(arr.astype(mx.float32), dtype=np.float32), "float32"


def _lossless_np_to_mx(arr: np.ndarray, target_dtype: mx.Dtype, encoding: Optional[str] = None) -> mx.array:
    """Restore an MLX array from lossless numpy representation (supporting legacy float16 files too)."""
    if encoding == "bfloat16_u16" or (arr.dtype == np.uint16 and target_dtype == mx.bfloat16):
        return mx.array(arr, dtype=mx.uint16).view(mx.bfloat16)
    return mx.array(arr, dtype=target_dtype)


def _fsync_fd(fd: int) -> None:
    if fd < 0:
        return
    try:
        if hasattr(os, "fdatasync"):
            os.fdatasync(fd)
        else:
            os.fsync(fd)
    except Exception:
        pass


def _fsync_dir(path: Path) -> None:
    try:
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except Exception:
        pass


def _copy_file_prefix_fsync(src: Path, dst: Path, n_bytes: int) -> None:
    """Atomically copy exact `n_bytes` prefix from `src` to `dst` in bounded 4 MiB chunks
    with F_NOCACHE (macOS) / aligned fdatasync + POSIX_FADV_DONTNEED (Linux)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.exists() and dst.exists() and src.resolve() == dst.resolve():
        fd = os.open(str(dst), os.O_RDONLY)
        try:
            _fsync_fd(fd)
            _drop_page_cache(fd, 0, 0)
        finally:
            os.close(fd)
        return
    chunk_sz = 4 * 1024 * 1024
    rem = max(0, int(n_bytes))
    tmp_dst = dst.with_name(f".{dst.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    out_fd = os.open(str(tmp_dst), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    try:
        _enable_nocache(out_fd)
        out_off = 0
        since_sync = 0
        if rem > 0 and src.exists():
            in_fd = os.open(str(src), os.O_RDONLY)
            try:
                _enable_nocache(in_fd)
                in_off = 0
                while rem > 0:
                    take = min(chunk_sz, rem)
                    buf = _pread_all(in_fd, take, in_off)
                    if not buf:
                        break
                    _pwrite_all(out_fd, buf, out_off)
                    n_got = len(buf)
                    in_off += n_got
                    out_off += n_got
                    rem -= n_got
                    since_sync += n_got
                    if (not _IS_DARWIN) and since_sync >= _LINUX_SYNC_INTERVAL_BYTES:
                        _fsync_fd(out_fd)
                        _drop_page_cache(out_fd, 0, 0)
                        since_sync = 0
            finally:
                _drop_page_cache(in_fd, 0, 0)
                os.close(in_fd)
        _fsync_fd(out_fd)
        _drop_page_cache(out_fd, 0, 0)
        os.close(out_fd)
        out_fd = -1
        os.replace(tmp_dst, dst)
        _fsync_dir(dst.parent)
    except Exception:
        if out_fd >= 0:
            try:
                os.close(out_fd)
            except Exception:
                pass
        try:
            tmp_dst.unlink(missing_ok=True)
        except Exception:
            pass
        raise


def _get_nvme_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        with _NVME_POOL_LOCK:
            if _NVME_POOL is None:
                _NVME_POOL = concurrent.futures.ThreadPoolExecutor(
                    max_workers=16, thread_name_prefix="hkv-mlx-nvme"
                )
    return _NVME_POOL


def _ensure_nofile(min_limit: int = 4096) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    try:
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
        if target > soft:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    except Exception:
        pass
    _NOFILE_BUMPED = True


def _enable_nocache(fd: int) -> None:
    if _IS_DARWIN:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except Exception:
            pass


def _drop_page_cache(fd: int, offset: int = 0, length: int = 0) -> None:
    if (not _IS_DARWIN) and _HAS_FADVISE and fd >= 0:
        try:
            os.posix_fadvise(fd, offset, length, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def _pwrite_all(fd: int, data: bytes, offset: int) -> None:
    mv = memoryview(data)
    written = 0
    total = len(mv)
    while written < total:
        n = os.pwrite(fd, mv[written:], offset + written)
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + written}")
        written += n
    _drop_page_cache(fd, offset, total)


def _pread_all(fd: int, size: int, offset: int) -> bytes:
    if size <= 0:
        return b""
    if size >= 524288:
        try:
            from horizonkv.native import native_pread_parallel

            raw = native_pread_parallel(fd, size, offset, num_threads=16)
            if raw is not None:
                _drop_page_cache(fd, offset, size)
                return raw
        except Exception:
            pass
    chunks: list[bytes] = []
    got = 0
    while got < size:
        chunk = os.pread(fd, size - got, offset + got)
        if not chunk:
            raise EOFError(f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})")
        chunks.append(chunk)
        got += len(chunk)
    _drop_page_cache(fd, offset, size)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _quant_int8_rows(x: mx.array) -> tuple[np.ndarray, np.ndarray]:
    """Per-token symmetric int8 quantization on GPU: (M, D) -> (int8 (M, D), fp16 (M,))."""
    xf = x.astype(mx.float32)
    amax = mx.max(mx.abs(xf), axis=-1, keepdims=True)
    scale = mx.clip(amax / 127.0, _FP16_MIN_POS_F, _FP16_MAX_F).astype(mx.float16)
    q = mx.clip(mx.round(xf / scale.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
    mx.eval(q, scale)
    return np.array(q, dtype=np.int8), np.array(scale, dtype=np.float16).reshape(-1)


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute positive float16 scale s so `127 * float32(s) >= amax` and `127 * float64(s) >= amax`."""
    amax_f64 = np.maximum(np.asarray(amax, dtype=np.float64), 0.0)
    amax_f32 = np.maximum(np.asarray(amax, dtype=np.float32), np.float32(0.0))
    raw = np.maximum((amax_f64 / 127.0).astype(np.float16), _FP16_MIN_POS)
    for _ in range(4):
        under = (
            ((raw.astype(np.float64) * 127.0) < amax_f64)
            | ((raw.astype(np.float32) * np.float32(127.0)) < amax_f32)
        ) & np.isfinite(raw)
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def _compute_sound_box_bounds_f32(
    x_f32: np.ndarray,  # (nb, B, D) float32
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute outward-rounded exact `[bmin, bmax, bscale]` guaranteeing `bmin*s <= xmin` & `bmax*s >= xmax`."""
    x = np.asarray(x_f32, dtype=np.float32)
    xmin = x.min(axis=1)
    xmax = x.max(axis=1)
    amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=1)
    bscale = _fp16_scale_ceil(amax)

    s64 = bscale.astype(np.float64)[:, None]
    bmin = np.clip(np.floor(xmin.astype(np.float64) / s64), -127.0, 127.0).astype(np.int8)
    bmax = np.clip(np.ceil(xmax.astype(np.float64) / s64), -127.0, 127.0).astype(np.int8)

    # Explicit IEEE-754 float32 outward-rounding guard
    s32 = bscale.astype(np.float32)[:, None]
    for _ in range(2):
        low_err = (bmin.astype(np.float32) * s32) > xmin
        high_err = (bmax.astype(np.float32) * s32) < xmax
        if not (np.any(low_err) or np.any(high_err)):
            break
        if np.any(low_err):
            bmin = np.where(low_err, np.maximum(bmin.astype(np.int16) - 1, -127).astype(np.int8), bmin)
        if np.any(high_err):
            bmax = np.where(high_err, np.minimum(bmax.astype(np.int16) + 1, 127).astype(np.int8), bmax)

    return bmin, bmax, bscale


def _compute_sound_box_bounds(
    x_i8: np.ndarray,   # (nb, B, D) int8
    s_f16: np.ndarray,  # (nb, B) float16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute outward-rounded exact `[bmin, bmax, bscale]` guaranteeing `bmin*s <= xmin` & `bmax*s >= xmax`."""
    x = x_i8.astype(np.float32) * s_f16.astype(np.float32)[:, :, None]
    return _compute_sound_box_bounds_f32(x)


def _normalize_cold_quant(cold_quant: str) -> str:
    cq = str(cold_quant).strip().lower()
    if cq not in ("int8", "wht4", "wht3"):
        raise ValueError(f"Unsupported cold_quant={cold_quant!r}; expected 'int8', 'wht4', or 'wht3'.")
    return cq


def mla_absorbed_attention(
    q_nope_abs: mx.array,
    q_pe: mx.array,
    c_kv: mx.array,
    k_pe: mx.array,
    scale: float,
    mask: Optional[Any] = None,
    latent_residual: Optional[tuple[mx.array, mx.array]] = None,
) -> mx.array:
    """Exact absorbed-space MLA attention: softmax((q_nope_abs @ c_KV^T + q_pe @ k_pe^T) * scale) @ c_KV.

    Accepts either 4D `(B, H, L, d_c)` / `(B, H, L, d_pe)` or 3D `(H, L, d_c)` / `(H, L, d_pe)`
    queries, paired with `c_kv` of shape `(B, 1, T, d_c)`, `(B, T, d_c)`, `(1, T, d_c)`, or `(T, d_c)`
    (and matching `k_pe`). Computations run in float32 for exact parity and cast output back to
    `q_nope_abs.dtype`.

    When `latent_residual=(c_res, log_z_res)` is provided, merges the pruned-tail latent centroid
    via exact online log-sum-exp in float32 (zero extra value storage in absorbed MLA!).
    """
    orig_dtype = q_nope_abs.dtype
    squeeze_batch = False
    if q_nope_abs.ndim == 3:
        squeeze_batch = True
        q_c = q_nope_abs[None]
        q_p = q_pe[None]
    else:
        q_c = q_nope_abs
        q_p = q_pe

    B, H, L, d_c = q_c.shape
    d_pe = int(q_p.shape[-1])

    if c_kv.ndim == 2:
        c_4 = c_kv[None, None, :, :]
        p_4 = k_pe[None, None, :, :]
    elif c_kv.ndim == 3:
        c_4 = c_kv[:, None, :, :] if c_kv.shape[0] == B else c_kv[None, :, :, :]
        p_4 = k_pe[:, None, :, :] if k_pe.shape[0] == B else k_pe[None, :, :, :]
    else:
        c_4 = c_kv
        p_4 = k_pe

    T = int(c_4.shape[-2])
    if T == 0:
        out = mx.zeros((B, H, L, d_c), dtype=orig_dtype)
        return out[0] if squeeze_batch else out

    qc_f = q_c.astype(mx.float32)
    qp_f = q_p.astype(mx.float32)
    cf = c_4.astype(mx.float32)
    pf = p_4.astype(mx.float32)

    scores = (mx.matmul(qc_f, cf.swapaxes(-1, -2)) + mx.matmul(qp_f, pf.swapaxes(-1, -2))) * float(scale)

    if mask is not None:
        if isinstance(mask, str):
            if mask == "causal":
                q_idx = mx.arange(T - L, T, dtype=mx.int32)[:, None]
                k_idx = mx.arange(T, dtype=mx.int32)[None, :]
                scores = mx.where(q_idx >= k_idx, scores, mx.array(-mx.inf, dtype=mx.float32))
            else:
                raise ValueError(f"Unsupported string mask: {mask!r}")
        elif isinstance(mask, mx.array):
            if mask.dtype == mx.bool_:
                scores = mx.where(mask, scores, mx.array(-mx.inf, dtype=mx.float32))
            else:
                scores = scores + mask.astype(mx.float32)
        else:
            raise ValueError(f"Unsupported mask type: {type(mask).__name__}")

    any_valid = mx.any(mx.isfinite(scores), axis=-1, keepdims=True)
    safe_scores = mx.where(any_valid, scores, mx.zeros_like(scores))
    if latent_residual is None:
        probs = mx.softmax(safe_scores, axis=-1, precise=True)
        probs = mx.where(any_valid, probs, mx.zeros_like(probs))
        out = mx.matmul(probs, cf).astype(orig_dtype)
        return out[0] if squeeze_batch else out

    res_c_raw, res_lz_raw = latent_residual
    res_c = res_c_raw.astype(mx.float32)
    res_lz = res_lz_raw.astype(mx.float32)
    if res_c.ndim == 2:
        res_c = res_c[None, :, None, :]
    elif res_c.ndim == 3:
        res_c = res_c[None, :, :, :]
    if res_lz.ndim == 1:
        res_lz = res_lz[None, :, None, None]
    elif res_lz.ndim == 2:
        res_lz = res_lz[None, :, :, None]
    elif res_lz.ndim == 3:
        res_lz = res_lz[None, :, :, :]

    m_e = mx.max(safe_scores, axis=-1, keepdims=True)
    exp_e = mx.where(any_valid, mx.exp(safe_scores - m_e), mx.zeros_like(safe_scores))
    z_e = mx.sum(exp_e, axis=-1, keepdims=True)
    num_e = mx.matmul(exp_e, cf)

    valid_res = mx.isfinite(res_lz) & any_valid
    safe_lz = mx.where(valid_res, res_lz, m_e)
    m_both = mx.maximum(m_e, safe_lz)
    scale_e = mx.exp(m_e - m_both)
    w_e = z_e * scale_e
    w_r = mx.where(valid_res, mx.exp(safe_lz - m_both), mx.zeros_like(m_both))
    den = mx.maximum(w_e + w_r, mx.array(1e-30, dtype=mx.float32))
    out_f32 = (num_e * scale_e + res_c * w_r) / den
    out_f32 = mx.where(any_valid, out_f32, mx.zeros_like(out_f32))
    out = out_f32.astype(orig_dtype)
    return out[0] if squeeze_batch else out


def _combine_caller_mask_mlx(
    caller_mask: Optional[Any],
    base_bool_mask: Optional[mx.array],  # (1, 1, q_len, K_active) bool or None
    key_pos: mx.array,                   # (K_active,) int32
    *,
    q_start: int,
    q_len: int,
    total_k: int,
    q_total: int,
) -> tuple[Optional[mx.array | str], Optional[mx.array]]:
    """Intersect/combine caller's custom MLX attention mask with HorizonKV's active key positions.

    Returns `(effective_mask, any_valid_row)` where `any_valid_row` is `None` when no custom mask
    was supplied or `(1, H_or_1, q_len, 1)` bool indicating rows with at least one unmasked key.
    """
    if caller_mask is None:
        return base_bool_mask, None
    if isinstance(caller_mask, str):
        if caller_mask == "causal":
            return base_bool_mask, None
        raise ValueError(f"Unsupported string attention mask: {caller_mask!r}")
    if not isinstance(caller_mask, mx.array):
        raise ValueError(f"Unsupported attention mask type: {type(caller_mask).__name__}")

    m = caller_mask
    if m.ndim == 2:
        if m.shape == (q_total, total_k):
            m = m[None, None, :, :]
        elif m.shape == (1, total_k):
            m = mx.broadcast_to(m[:, None, None, :], (1, 1, q_total, total_k))
        else:
            raise ValueError(
                f"Unsupported 2D attention mask shape {tuple(m.shape)} for q_total={q_total}, total_k={total_k}"
            )
    elif m.ndim == 3:
        if m.shape[0] == 1 and m.shape[1] == q_total and m.shape[2] == total_k:
            m = m[:, None, :, :]
        elif m.shape[1] == q_total and m.shape[2] == total_k:
            m = m[None, :, :, :]
        else:
            raise ValueError(
                f"Unsupported 3D attention mask shape {tuple(m.shape)} for q_total={q_total}, total_k={total_k}"
            )
    elif m.ndim == 4:
        if m.shape[0] != 1 or m.shape[-2] != q_total or m.shape[-1] != total_k:
            raise ValueError(
                f"Unsupported 4D attention mask shape {tuple(m.shape)} for B=1, q_total={q_total}, total_k={total_k}"
            )
    else:
        raise ValueError(f"Unsupported attention mask rank {m.ndim}; expected 2D, 3D, or 4D.")

    m_sub = m[:, :, q_start : q_start + q_len, :]
    m_sel = mx.take(m_sub, key_pos, axis=-1)
    if m_sel.dtype == mx.bool_:
        eff = (m_sel & base_bool_mask) if base_bool_mask is not None else m_sel
        any_valid = mx.any(eff, axis=-1, keepdims=True)
        # Keep SDPA NaN-free on fully-masked rows by unmasking col 0 inside SDPA and zeroing output after
        safe_eff = mx.where(any_valid, eff, mx.ones_like(eff))
        return safe_eff, any_valid
    m_f32 = m_sel.astype(mx.float32)
    if base_bool_mask is not None:
        m_f32 = mx.where(base_bool_mask, m_f32, mx.array(-mx.inf, dtype=mx.float32))
    any_valid = mx.any(mx.isfinite(m_f32), axis=-1, keepdims=True)
    safe_eff = mx.where(any_valid, m_f32, mx.zeros_like(m_f32))
    return safe_eff, any_valid


class HorizonMLACache:
    """Strictly O(1)-GPU + O(1)-Host-RAM NVMe Direct-I/O cache for one MLA layer.

    Stores:
      - L0 sinks (`sink` tokens) + L1_hot (`hot_window` tokens) in GPU `dtype` (default `bf16`).
      - Cold L4 tokens (`[sink .. hot_start)`) in either NVMe Direct-I/O (`F_NOCACHE`) packed
        `B=16` int8 blocks + exact `[floor(min), ceil(max)]` box index (`disk_path != None`),
        or contiguous host RAM arrays (`disk_path is None`).
    """

    def __init__(
        self,
        kv_lora_rank: int = 512,
        qk_rope_head_dim: int = 64,
        *,
        sink: int = 16,
        hot_window: int = 512,
        disk_path: Optional[Path] = None,
        box_block_size: int = 16,
        box_top_blocks: int = 96,
        top_tokens: int = 384,
        k_per_query: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        max_l4_tokens: int = 2048,
        refresh_interval: int = 16,
        dtype: mx.Dtype = mx.bfloat16,
        unlink_on_close: bool = True,
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        value_residual: bool = False,
        cold_quant: str = "int8",
        _session_cipher: Optional[Any] = None,
        _layer_cipher: Optional[Any] = None,
    ):
        self.d_c = int(kv_lora_rank)
        self.d_pe = int(qk_rope_head_dim)
        self.sink = int(sink)
        self.hot_window = int(hot_window)
        self.box_block_size = max(1, int(box_block_size))
        self.box_top_blocks = int(box_top_blocks)
        self.top_tokens = int(top_tokens)
        self.k_per_query = int(k_per_query)
        self.expand_lo = int(expand_lo)
        self.expand_hi = int(expand_hi)
        self.max_l4_tokens = max(64, int(max_l4_tokens))
        self.refresh_interval = max(1, int(refresh_interval))
        self.dtype = dtype
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self._unlink_on_close = bool(unlink_on_close)
        self.value_residual: bool = bool(value_residual)
        self.cold_quant: str = _normalize_cold_quant(cold_quant)
        self._wht_bits: int = 4 if self.cold_quant == "wht4" else (3 if self.cold_quant == "wht3" else 0)
        self._rc_wht: int = 0
        self._rp_wht: int = 0
        self._mu_c: Optional[np.ndarray] = None
        self._mu_pe: Optional[np.ndarray] = None

        self.offset: int = 0
        self.n_sink: int = 0
        self.hot_start: int = 0

        # Strictly O(1) GPU state: L0 sinks + L1_hot ring
        self.sink_c = mx.zeros((self.sink, self.d_c), dtype=self.dtype)
        self.sink_pe = mx.zeros((self.sink, self.d_pe), dtype=self.dtype)
        self.hot_c = mx.zeros((0, self.d_c), dtype=self.dtype)
        self.hot_pe = mx.zeros((0, self.d_pe), dtype=self.dtype)
        self.hot_pos = mx.zeros((0,), dtype=mx.int32)

        # Transient single-token decode working set (reused for refresh_interval steps)
        self._dec_c: Optional[mx.array] = None
        self._dec_pe: Optional[mx.array] = None
        self._dec_pos: Optional[mx.array] = None
        self._dec_age: int = 0
        self._dec_res_c: Optional[mx.array] = None
        self._dec_res_pe: Optional[mx.array] = None
        self._dec_res_log_z: Optional[mx.array] = None
        self._dec_res_log_neff: Optional[mx.array] = None
        self._dec_res_scale: float = 0.0
        self._dec_res_fresh: bool = False
        self._last_cold_pos: mx.array = mx.zeros((0,), dtype=mx.int32)
        self._last_sel_cold_idx: Optional[np.ndarray] = None
        self._inflight_box_raw: Optional[tuple[int, bytes]] = None

        # Exact os.pread byte telemetry
        self.last_pread_box_bytes: int = 0
        self.last_pread_cand_bytes: int = 0
        self.last_pread_span_bytes: int = 0
        self.last_pread_total_bytes: int = 0

        # Cold L4 packed block + exact min-max bounding box dtypes
        B, dc, dpe = self.box_block_size, self.d_c, self.d_pe
        if self._wht_bits > 0:
            from horizonkv.wht_quant import wht_any_record_bytes

            self._rc_wht = wht_any_record_bytes(dc, self._wht_bits)
            self._rp_wht = wht_any_record_bytes(dpe, self._wht_bits)
            self._tok_bytes = self._rc_wht + self._rp_wht + 4
            self._blk_dtype = np.dtype(
                [
                    ("c_wht", np.uint8, (B, self._rc_wht)),
                    ("pe_wht", np.uint8, (B, self._rp_wht)),
                    ("pos", np.int32, (B,)),
                ],
                align=False,
            )
        else:
            self._tok_bytes = dc + dpe + 8  # int8 c + int8 pe + fp16 cs + fp16 ps + i32 pos
            self._blk_dtype = np.dtype(
                [
                    ("c", np.int8, (B, dc)),
                    ("pe", np.int8, (B, dpe)),
                    ("cs", np.float16, (B,)),
                    ("ps", np.float16, (B,)),
                    ("pos", np.int32, (B,)),
                ],
                align=False,
            )
        # Exact [floor(min), ceil(max)] bounding box over [c_KV, k_pe] with separate scales
        self._box_dtype = np.dtype(
            [
                ("c_min", np.int8, (dc,)),
                ("c_max", np.int8, (dc,)),
                ("pe_min", np.int8, (dpe,)),
                ("pe_max", np.int8, (dpe,)),
                ("c_scale", np.float16),
                ("pe_scale", np.float16),
            ],
            align=False,
        )
        self._blk_bytes: int = int(self._blk_dtype.itemsize)
        self._box_bytes: int = int(self._box_dtype.itemsize)

        # Optional per-session hardware AES-256-GCM AEAD encryption + crypto-shredding
        self._session_cipher: Optional[Any] = None
        self._layer_cipher: Optional[Any] = None
        if _layer_cipher is not None:
            self._session_cipher = _session_cipher if _session_cipher is not None else _layer_cipher.session
            self._session_cipher.retain()
            self._layer_cipher = _layer_cipher
        elif encrypt_l4 or encryption_key is not None:
            from horizonkv.crypto import L4SessionCipher

            self._session_cipher = L4SessionCipher(master_key=encryption_key)
            self._layer_cipher = self._session_cipher.for_layer(0)
        self.encrypt_l4: bool = self._layer_cipher is not None
        self._disk_blk_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._blk_bytes) if self._layer_cipher is not None else self._blk_bytes
        )
        self._disk_box_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._box_bytes) if self._layer_cipher is not None else self._box_bytes
        )

        # RAM-mode cold archive buffers (used only when disk_path is None)
        self._ram_cap: int = 0
        self._ram_c: Optional[np.ndarray] = None
        self._ram_pe: Optional[np.ndarray] = None
        self._ram_cs: Optional[np.ndarray] = None
        self._ram_ps: Optional[np.ndarray] = None
        self._ram_pos: Optional[np.ndarray] = None

        # NVMe Direct-I/O state
        self._n_cold: int = 0
        self._n_blocks: int = 0
        self._tail_n: int = 0
        self._blk_fd: int = -1
        self._box_fd: int = -1
        self._blk_file: Optional[Path] = None
        self._box_file: Optional[Path] = None
        self._owns_fds: bool = True

        # Immutable base + isolated ephemeral-key delta overlay (for O_RDONLY resumed sessions)
        self._base_readonly: bool = False
        self._base_n_blocks: int = 0
        self._delta_blk_fd: int = -1
        self._delta_box_fd: int = -1
        self._delta_blk_file: Optional[Path] = None
        self._delta_box_file: Optional[Path] = None
        self._delta_session_cipher: Optional[Any] = None
        self._delta_layer_cipher: Optional[Any] = None

        self._tail_c: Optional[np.ndarray] = None
        self._tail_pe: Optional[np.ndarray] = None
        self._tail_cs: Optional[np.ndarray] = None
        self._tail_ps: Optional[np.ndarray] = None
        self._tail_pos: Optional[np.ndarray] = None
        self._tail_c_wht: Optional[np.ndarray] = None
        self._tail_pe_wht: Optional[np.ndarray] = None
        self._ram_c_wht: Optional[np.ndarray] = None
        self._ram_pe_wht: Optional[np.ndarray] = None

        if self.disk_path is not None:
            self._open_disk_files(self.disk_path)

    def _init_tail_buffers(self) -> None:
        B, dc, dpe = self.box_block_size, self.d_c, self.d_pe
        if self._wht_bits > 0:
            self._tail_c_wht = np.empty((B, self._rc_wht), dtype=np.uint8)
            self._tail_pe_wht = np.empty((B, self._rp_wht), dtype=np.uint8)
            self._tail_c = None
            self._tail_pe = None
            self._tail_cs = None
            self._tail_ps = None
        else:
            self._tail_c = np.empty((B, dc), dtype=np.int8)
            self._tail_pe = np.empty((B, dpe), dtype=np.int8)
            self._tail_cs = np.empty((B,), dtype=np.float16)
            self._tail_ps = np.empty((B,), dtype=np.float16)
            self._tail_c_wht = None
            self._tail_pe_wht = None
        self._tail_pos = np.full((B,), -1, dtype=np.int32)

    def _clear_dec_state(self) -> None:
        self._dec_c = None
        self._dec_pe = None
        self._dec_pos = None
        self._dec_age = 0
        self._dec_res_c = None
        self._dec_res_pe = None
        self._dec_res_log_z = None
        self._dec_res_log_neff = None
        self._dec_res_fresh = False

    def _open_disk_files(self, path: Path) -> None:
        _ensure_nofile(4096)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._blk_file = Path(f"{path}.mla.blk")
        self._box_file = Path(f"{path}.mla.box")
        self._blk_fd = os.open(str(self._blk_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        self._box_fd = os.open(str(self._box_file), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        _enable_nocache(self._blk_fd)
        _enable_nocache(self._box_fd)
        self._owns_fds = True
        self._init_tail_buffers()

    def _ensure_delta_files(self) -> None:
        """Lazily open isolated temp delta files so resumed sessions stay immutable & never reuse GCM nonces."""
        if self._delta_blk_fd >= 0 and self._delta_box_fd >= 0:
            return
        _ensure_nofile(4096)
        tag = f".hkv_mla_delta_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        parent = self._blk_file.parent if self._blk_file is not None else Path(tempfile.gettempdir())
        try:
            parent.mkdir(parents=True, exist_ok=True)
            d_blk = parent / f"{tag}.mla.blk"
            d_box = parent / f"{tag}.mla.box"
            bfd = os.open(str(d_blk), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                xfd = os.open(str(d_box), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            except Exception:
                os.close(bfd)
                d_blk.unlink(missing_ok=True)
                raise
        except OSError:
            fallback = Path(tempfile.gettempdir())
            d_blk = fallback / f"{tag}.mla.blk"
            d_box = fallback / f"{tag}.mla.box"
            bfd = os.open(str(d_blk), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            try:
                xfd = os.open(str(d_box), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
            except Exception:
                os.close(bfd)
                d_blk.unlink(missing_ok=True)
                raise
        self._delta_blk_file = d_blk
        self._delta_box_file = d_box
        self._delta_blk_fd = bfd
        self._delta_box_fd = xfd
        if self._layer_cipher is not None and self._delta_layer_cipher is None:
            from horizonkv.crypto import L4SessionCipher

            # Dedicated fresh ephemeral key+salt for delta overlay files so multiple concurrent
            # resumes from the same saved snapshot NEVER reuse a GCM nonce!
            self._delta_session_cipher = L4SessionCipher(master_key=None, ephemeral=True)
            self._delta_layer_cipher = self._delta_session_cipher.for_layer(self._layer_cipher.layer_idx)
        _enable_nocache(self._delta_blk_fd)
        _enable_nocache(self._delta_box_fd)

    @property
    def is_disk(self) -> bool:
        return self.disk_path is not None

    def close(self) -> None:
        if getattr(self, "_owns_fds", False):
            for attr in ("_blk_fd", "_box_fd"):
                fd = getattr(self, attr, -1)
                if fd >= 0:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
                    setattr(self, attr, -1)
            if getattr(self, "_unlink_on_close", False) and not getattr(self, "_base_readonly", False):
                for p in (self._blk_file, self._box_file):
                    if p is not None:
                        try:
                            p.unlink(missing_ok=True)
                        except Exception:
                            pass
        for attr in ("_delta_blk_fd", "_delta_box_fd"):
            fd = getattr(self, attr, -1)
            if fd >= 0:
                try:
                    os.close(fd)
                except Exception:
                    pass
                setattr(self, attr, -1)
        for p in (getattr(self, "_delta_blk_file", None), getattr(self, "_delta_box_file", None)):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
        self._delta_blk_file = None
        self._delta_box_file = None
        dsc = getattr(self, "_delta_session_cipher", None)
        if dsc is not None:
            self._delta_session_cipher = None
            self._delta_layer_cipher = None
            dsc.release()
        sc = getattr(self, "_session_cipher", None)
        if sc is not None:
            self._session_cipher = None
            self._layer_cipher = None
            sc.release()
        gpin = getattr(self, "_gen_pin", None)
        if gpin is not None:
            self._gen_pin = None
            try:
                gpin.release()
            except Exception:
                pass

    def __del__(self) -> None:
        self.close()

    def __deepcopy__(self, memo: dict[int, Any]) -> "HorizonMLACache":
        """Safe deep copy for mlx_lm LRUPromptCache without double-closing NVMe fds or reusing GCM nonces."""
        new_dp: Optional[Path] = None
        if self.disk_path is not None:
            if self._base_readonly:
                new_dp = Path(tempfile.gettempdir()) / f"hkv_mla_fork_{os.getpid()}_{uuid.uuid4().hex[:8]}"
            else:
                new_dp = self.disk_path.parent / f"{self.disk_path.name}_fork_{uuid.uuid4().hex[:8]}"
        fork_sc: Optional[Any] = None
        fork_lc: Optional[Any] = None
        if self.encrypt_l4:
            if self._session_cipher is None:
                raise RuntimeError("Encrypted MLA cache has already been closed / crypto-shredded.")
            fork_sc = self._session_cipher.spawn_fork()
            lidx = self._layer_cipher.layer_idx if self._layer_cipher is not None else 0
            fork_lc = fork_sc.for_layer(lidx)
        try:
            clone = HorizonMLACache(
                kv_lora_rank=self.d_c,
                qk_rope_head_dim=self.d_pe,
                sink=self.sink,
                hot_window=self.hot_window,
                disk_path=new_dp,
                box_block_size=self.box_block_size,
                box_top_blocks=self.box_top_blocks,
                top_tokens=self.top_tokens,
                k_per_query=self.k_per_query,
                expand_lo=self.expand_lo,
                expand_hi=self.expand_hi,
                max_l4_tokens=self.max_l4_tokens,
                refresh_interval=self.refresh_interval,
                dtype=self.dtype,
                unlink_on_close=True,
                encrypt_l4=self.encrypt_l4,
                value_residual=self.value_residual,
                cold_quant=self.cold_quant,
                _session_cipher=fork_sc,
                _layer_cipher=fork_lc,
            )
        finally:
            if fork_sc is not None:
                fork_sc.release()
        try:
            memo[id(self)] = clone
            clone.offset = self.offset
            clone.n_sink = self.n_sink
            clone.hot_start = self.hot_start
            clone.sink_c = mx.contiguous(self.sink_c)
            clone.sink_pe = mx.contiguous(self.sink_pe)
            clone.hot_c = mx.contiguous(self.hot_c)
            clone.hot_pe = mx.contiguous(self.hot_pe)
            clone.hot_pos = mx.contiguous(self.hot_pos)
            clone._dec_c = mx.contiguous(self._dec_c) if self._dec_c is not None else None
            clone._dec_pe = mx.contiguous(self._dec_pe) if self._dec_pe is not None else None
            clone._dec_pos = mx.contiguous(self._dec_pos) if self._dec_pos is not None else None
            clone._dec_age = int(self._dec_age)
            clone._mu_c = self._mu_c.copy() if self._mu_c is not None else None
            clone._mu_pe = self._mu_pe.copy() if self._mu_pe is not None else None

            if self.is_disk:
                clone._n_cold = self._n_cold
                clone._n_blocks = self._n_blocks
                clone._tail_n = self._tail_n
                if self._n_blocks > 0:
                    sub = 2048
                    for b0 in range(0, self._n_blocks, sub):
                        b1 = min(b0 + sub, self._n_blocks)
                        cnt = b1 - b0
                        blk_pt = self._pread_blk_range_plain(b0, cnt)
                        box_pt, _ = self._pread_box_range_plain(b0, cnt)
                        if clone._layer_cipher is not None:
                            blk_dst = clone._layer_cipher.encrypt_records("blk", b0, blk_pt, clone._blk_bytes)
                            box_dst = clone._layer_cipher.encrypt_records("box", b0, box_pt, clone._box_bytes)
                        else:
                            blk_dst, box_dst = blk_pt, box_pt
                        _pwrite_all(clone._blk_fd, blk_dst, b0 * clone._disk_blk_bytes)
                        _pwrite_all(clone._box_fd, box_dst, b0 * clone._disk_box_bytes)
                if self._tail_n > 0:
                    tn = self._tail_n
                    if self._wht_bits > 0:
                        clone._tail_c_wht[:tn] = self._tail_c_wht[:tn]
                        clone._tail_pe_wht[:tn] = self._tail_pe_wht[:tn]
                    else:
                        clone._tail_c[:tn] = self._tail_c[:tn]
                        clone._tail_pe[:tn] = self._tail_pe[:tn]
                        clone._tail_cs[:tn] = self._tail_cs[:tn]
                        clone._tail_ps[:tn] = self._tail_ps[:tn]
                    clone._tail_pos[:tn] = self._tail_pos[:tn]
            elif self._n_cold > 0:
                # Allocate destination RAM arrays while clone._n_cold == 0, copy valid slice, THEN set _n_cold!
                clone._ensure_ram_cap(self._n_cold)
                n = self._n_cold
                if self._wht_bits > 0:
                    clone._ram_c_wht[:n] = self._ram_c_wht[:n]
                    clone._ram_pe_wht[:n] = self._ram_pe_wht[:n]
                else:
                    clone._ram_c[:n] = self._ram_c[:n]
                    clone._ram_pe[:n] = self._ram_pe[:n]
                    clone._ram_cs[:n] = self._ram_cs[:n]
                    clone._ram_ps[:n] = self._ram_ps[:n]
                clone._ram_pos[:n] = self._ram_pos[:n]
                clone._n_cold = n
            return clone
        except Exception:
            clone.close()
            raise

    # --- Standard mlx_lm cache protocol ---

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: Optional[int] = None,
    ) -> Optional[str | mx.array]:
        if window_size is not None:
            rinds = mx.arange(self.offset + N, dtype=mx.int32)
            linds = mx.arange(self.offset, self.offset + N, dtype=mx.int32)[:, None]
            return (linds >= rinds[None, :]) & (linds < rinds[None, :] + int(window_size))
        if N == 1:
            return None
        if return_array:
            rinds = mx.arange(self.offset + N, dtype=mx.int32)
            linds = mx.arange(self.offset, self.offset + N, dtype=mx.int32)[:, None]
            return linds >= rinds[None, :]
        return "causal"

    @property
    def state(self) -> list[mx.array]:
        out = [self.sink_c, self.sink_pe, self.hot_c, self.hot_pe, self.hot_pos]
        if self._dec_c is not None and self._dec_pe is not None:
            out.extend([self._dec_c, self._dec_pe])
        return out

    @state.setter
    def state(self, v: Any) -> None:
        if not v:
            return
        self.sink_c, self.sink_pe, self.hot_c, self.hot_pe, self.hot_pos = v[:5]

    def size(self) -> int:
        return int(self.offset)

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return True

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, int(n)))
        if n > 0:
            self.truncate(self.offset - n)
        return n

    @property
    def nbytes(self) -> int:
        return self.gpu_kv_bytes()

    # --- Telemetry API ---

    def n_tokens(self) -> int:
        return int(self.offset)

    def n_cold_tokens(self) -> int:
        return int(self._n_cold)

    def hot_kv_bytes(self) -> int:
        """Exact permanent GPU VRAM bytes held by L0 sinks + L1_hot window."""
        return int(
            int(self.sink_c.nbytes)
            + int(self.sink_pe.nbytes)
            + int(self.hot_c.nbytes)
            + int(self.hot_pe.nbytes)
            + int(self.hot_pos.nbytes)
        )

    def working_set_bytes(self) -> int:
        """Exact GPU VRAM bytes currently held by the paged-in L4 decode working set (`_dec_c`, `_dec_pe`)."""
        tot = 0
        if self._dec_c is not None:
            tot += int(self._dec_c.nbytes)
        if self._dec_pe is not None:
            tot += int(self._dec_pe.nbytes)
        return tot

    def gpu_kv_bytes(self) -> int:
        """Exact total live GPU VRAM bytes held by L0 sinks + L1_hot window + active decode working set."""
        return self.hot_kv_bytes() + self.working_set_bytes()

    def host_bytes(self) -> int:
        """Exact permanent host RAM bytes held by L4 (< 8 KiB / 0 B in NVMe Direct-I/O mode)."""
        if self.is_disk:
            return int(self._tail_n * self._tok_bytes)
        return int(self._n_cold * self._tok_bytes)

    def disk_bytes(self) -> int:
        """Exact NVMe bytes stored on disk (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        return int(self._n_blocks * (self._disk_blk_bytes + self._disk_box_bytes))

    # --- Cold L4 storage internals ---

    def _ensure_ram_cap(self, need: int) -> None:
        if need <= self._ram_cap:
            return
        nc = max(512, self._ram_cap * 2)
        while nc < need:
            nc *= 2
        rpos = np.full((nc,), -1, dtype=np.int32)
        if self._wht_bits > 0:
            rcw = np.empty((nc, self._rc_wht), dtype=np.uint8)
            rpw = np.empty((nc, self._rp_wht), dtype=np.uint8)
            if self._n_cold > 0 and self._ram_c_wht is not None:
                n = self._n_cold
                rcw[:n] = self._ram_c_wht[:n]
                rpw[:n] = self._ram_pe_wht[:n]
                rpos[:n] = self._ram_pos[:n]
            self._ram_c_wht, self._ram_pe_wht = rcw, rpw
        else:
            rc = np.empty((nc, self.d_c), dtype=np.int8)
            rpe = np.empty((nc, self.d_pe), dtype=np.int8)
            rcs = np.empty((nc,), dtype=np.float16)
            rps = np.empty((nc,), dtype=np.float16)
            if self._n_cold > 0 and self._ram_c is not None:
                n = self._n_cold
                rc[:n] = self._ram_c[:n]
                rpe[:n] = self._ram_pe[:n]
                rcs[:n] = self._ram_cs[:n]
                rps[:n] = self._ram_ps[:n]
                rpos[:n] = self._ram_pos[:n]
            self._ram_c, self._ram_pe = rc, rpe
            self._ram_cs, self._ram_ps = rcs, rps
        self._ram_pos = rpos
        self._ram_cap = nc

    def _write_blocks_disk_wht(
        self,
        c_wht_b: np.ndarray,   # (nb, B, rc) uint8
        pe_wht_b: np.ndarray,  # (nb, B, rp) uint8
        pos_b: np.ndarray,     # (nb, B) int32
    ) -> None:
        from horizonkv.wht_quant import wht_dequantize_any

        nb = int(c_wht_b.shape[0])
        if nb == 0:
            return
        B = self.box_block_size
        blks = np.empty((nb,), dtype=self._blk_dtype)
        blks["c_wht"] = c_wht_b
        blks["pe_wht"] = pe_wht_b
        blks["pos"] = pos_b

        # Reconstruct exact stored WHT latents in original space so `.mla.box` stays 100% sound!
        c_dec = wht_dequantize_any(c_wht_b.reshape(nb * B, self._rc_wht), dim=self.d_c, bits=self._wht_bits)
        pe_dec = wht_dequantize_any(pe_wht_b.reshape(nb * B, self._rp_wht), dim=self.d_pe, bits=self._wht_bits)
        if self._mu_c is not None:
            c_dec = c_dec + self._mu_c[None, :]
        if self._mu_pe is not None:
            pe_dec = pe_dec + self._mu_pe[None, :]

        c_min_q, c_max_q, c_scale = _compute_sound_box_bounds_f32(c_dec.reshape(nb, B, self.d_c))
        pe_min_q, pe_max_q, pe_scale = _compute_sound_box_bounds_f32(pe_dec.reshape(nb, B, self.d_pe))

        boxes = np.empty((nb,), dtype=self._box_dtype)
        boxes["c_min"] = c_min_q
        boxes["c_max"] = c_max_q
        boxes["pe_min"] = pe_min_q
        boxes["pe_max"] = pe_max_q
        boxes["c_scale"] = c_scale
        boxes["pe_scale"] = pe_scale

        blk_raw = blks.tobytes()
        box_raw = boxes.tobytes()
        if self._base_readonly:
            self._ensure_delta_files()
            rel_idx = self._n_blocks - self._base_n_blocks
            if self._delta_layer_cipher is not None:
                blk_raw = self._delta_layer_cipher.encrypt_records("blk", rel_idx, blk_raw, self._blk_bytes)
                box_raw = self._delta_layer_cipher.encrypt_records("box", rel_idx, box_raw, self._box_bytes)
            _pwrite_all(self._delta_blk_fd, blk_raw, rel_idx * self._disk_blk_bytes)
            _pwrite_all(self._delta_box_fd, box_raw, rel_idx * self._disk_box_bytes)
        else:
            if self._layer_cipher is not None:
                blk_raw = self._layer_cipher.encrypt_records("blk", self._n_blocks, blk_raw, self._blk_bytes)
                box_raw = self._layer_cipher.encrypt_records("box", self._n_blocks, box_raw, self._box_bytes)
            _pwrite_all(self._blk_fd, blk_raw, self._n_blocks * self._disk_blk_bytes)
            _pwrite_all(self._box_fd, box_raw, self._n_blocks * self._disk_box_bytes)
        self._n_blocks += nb

    def _write_blocks_disk(
        self,
        c_b: np.ndarray,    # (nb, B, d_c) int8
        pe_b: np.ndarray,   # (nb, B, d_pe) int8
        cs_b: np.ndarray,   # (nb, B) float16
        ps_b: np.ndarray,   # (nb, B) float16
        pos_b: np.ndarray,  # (nb, B) int32
    ) -> None:
        nb = int(c_b.shape[0])
        if nb == 0:
            return
        blks = np.empty((nb,), dtype=self._blk_dtype)
        blks["c"] = c_b
        blks["pe"] = pe_b
        blks["cs"] = cs_b
        blks["ps"] = ps_b
        blks["pos"] = pos_b

        # Exact sound outward-rounded [floor(min), ceil(max)] bounding boxes over c_KV and k_pe
        c_min_q, c_max_q, c_scale = _compute_sound_box_bounds(c_b, cs_b)
        pe_min_q, pe_max_q, pe_scale = _compute_sound_box_bounds(pe_b, ps_b)

        boxes = np.empty((nb,), dtype=self._box_dtype)
        boxes["c_min"] = c_min_q
        boxes["c_max"] = c_max_q
        boxes["pe_min"] = pe_min_q
        boxes["pe_max"] = pe_max_q
        boxes["c_scale"] = c_scale
        boxes["pe_scale"] = pe_scale

        blk_raw = blks.tobytes()
        box_raw = boxes.tobytes()
        if self._base_readonly:
            self._ensure_delta_files()
            rel_idx = self._n_blocks - self._base_n_blocks
            if self._delta_layer_cipher is not None:
                blk_raw = self._delta_layer_cipher.encrypt_records("blk", rel_idx, blk_raw, self._blk_bytes)
                box_raw = self._delta_layer_cipher.encrypt_records("box", rel_idx, box_raw, self._box_bytes)
            _pwrite_all(self._delta_blk_fd, blk_raw, rel_idx * self._disk_blk_bytes)
            _pwrite_all(self._delta_box_fd, box_raw, rel_idx * self._disk_box_bytes)
        else:
            if self._layer_cipher is not None:
                blk_raw = self._layer_cipher.encrypt_records("blk", self._n_blocks, blk_raw, self._blk_bytes)
                box_raw = self._layer_cipher.encrypt_records("box", self._n_blocks, box_raw, self._box_bytes)
            _pwrite_all(self._blk_fd, blk_raw, self._n_blocks * self._disk_blk_bytes)
            _pwrite_all(self._box_fd, box_raw, self._n_blocks * self._disk_box_bytes)
        self._n_blocks += nb

    def _pread_blk_range_plain(self, b0: int, cnt: int) -> bytes:
        """Read & decrypt contiguous plaintext `.mla.blk` records `[b0, b0+cnt)` across base + delta."""
        if cnt <= 0:
            return b""
        bsz = self._disk_blk_bytes
        plain_bsz = self._blk_bytes
        if not self._base_readonly:
            raw = _pread_all(self._blk_fd, cnt * bsz, b0 * bsz)
            return self._layer_cipher.decrypt_records("blk", b0, raw, plain_bsz) if self._layer_cipher is not None else raw
        base_n = self._base_n_blocks
        b1 = b0 + cnt
        parts: list[bytes] = []
        if b0 < base_n:
            hi = min(b1, base_n)
            c0 = hi - b0
            raw = _pread_all(self._blk_fd, c0 * bsz, b0 * bsz)
            if self._layer_cipher is not None:
                raw = self._layer_cipher.decrypt_records("blk", b0, raw, plain_bsz)
            parts.append(raw)
        if b1 > base_n:
            lo = max(b0, base_n)
            rel = lo - base_n
            c1 = b1 - lo
            raw = _pread_all(self._delta_blk_fd, c1 * bsz, rel * bsz)
            if self._delta_layer_cipher is not None:
                raw = self._delta_layer_cipher.decrypt_records("blk", rel, raw, plain_bsz)
            parts.append(raw)
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def _pread_box_range_plain(self, b0: int, cnt: int) -> tuple[bytes, int]:
        """Read & decrypt contiguous plaintext `.mla.box` records `[b0, b0+cnt)` across base + delta."""
        if cnt <= 0:
            return b"", 0
        xsz = self._disk_box_bytes
        plain_xsz = self._box_bytes
        if not self._base_readonly:
            raw = _pread_all(self._box_fd, cnt * xsz, b0 * xsz)
            rb = len(raw)
            if self._layer_cipher is not None:
                raw = self._layer_cipher.decrypt_records("box", b0, raw, plain_xsz)
            return raw, rb
        base_n = self._base_n_blocks
        b1 = b0 + cnt
        parts: list[bytes] = []
        rb = 0
        if b0 < base_n:
            hi = min(b1, base_n)
            c0 = hi - b0
            raw = _pread_all(self._box_fd, c0 * xsz, b0 * xsz)
            rb += len(raw)
            if self._layer_cipher is not None:
                raw = self._layer_cipher.decrypt_records("box", b0, raw, plain_xsz)
            parts.append(raw)
        if b1 > base_n:
            lo = max(b0, base_n)
            rel = lo - base_n
            c1 = b1 - lo
            raw = _pread_all(self._delta_box_fd, c1 * xsz, rel * xsz)
            rb += len(raw)
            if self._delta_layer_cipher is not None:
                raw = self._delta_layer_cipher.decrypt_records("box", rel, raw, plain_xsz)
            parts.append(raw)
        return (parts[0] if len(parts) == 1 else b"".join(parts)), rb

    def _read_blocks_disk_counted(self, blk_ids: np.ndarray) -> tuple[np.ndarray, int]:
        """Coalesced (and QD=16 parallel for scattered runs) NVMe pread returning `(blocks, bytes_read)`."""
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._blk_dtype), 0
        base_n = self._base_n_blocks if self._base_readonly else self._n_blocks
        runs: list[tuple[int, int, int, int, bool]] = []
        s0 = 0
        for i in range(1, nb):
            prev = int(blk_ids[i - 1])
            curr = int(blk_ids[i])
            if curr != prev + 1 or (prev < base_n <= curr):
                bl0 = int(blk_ids[s0])
                runs.append((s0, i, bl0, prev + 1, bl0 >= base_n))
                s0 = i
        bl0 = int(blk_ids[s0])
        runs.append((s0, nb, bl0, int(blk_ids[nb - 1]) + 1, bl0 >= base_n))

        bsz = self._disk_blk_bytes
        plain_bsz = self._blk_bytes
        base_lc = self._layer_cipher
        delta_lc = self._delta_layer_cipher
        base_fd = self._blk_fd
        delta_fd = self._delta_blk_fd
        if len(runs) <= 4:
            out = np.empty((nb,), dtype=self._blk_dtype)
            read_bytes = 0
            for os0, os1, bl, bh, is_delta in runs:
                cnt = bh - bl
                fd = delta_fd if is_delta else base_fd
                lc = delta_lc if is_delta else base_lc
                rec_start = (bl - base_n) if is_delta else bl
                raw = _pread_all(fd, cnt * bsz, rec_start * bsz)
                read_bytes += len(raw)
                if lc is not None:
                    raw = lc.decrypt_records("blk", rec_start, raw, plain_bsz)
                out[os0:os1] = np.frombuffer(raw, dtype=self._blk_dtype, count=cnt)
            return out, read_bytes

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _worker(sub_runs: list[tuple[int, int, int, int, bool]]) -> tuple[bytes, int]:
            parts: list[bytes] = []
            rb = 0
            for _, _, bl, bh, is_delta in sub_runs:
                fd = delta_fd if is_delta else base_fd
                lc = delta_lc if is_delta else base_lc
                rec_start = (bl - base_n) if is_delta else bl
                raw = _pread_all(fd, (bh - bl) * bsz, rec_start * bsz)
                rb += len(raw)
                if lc is not None:
                    raw = lc.decrypt_records("blk", rec_start, raw, plain_bsz)
                parts.append(raw)
            return b"".join(parts), rb

        futs = [pool.submit(_worker, runs[w : w + step]) for w in range(0, len(runs), step)]
        # Wait for ALL workers before propagating any exception so fd is never closed mid-pread
        concurrent.futures.wait(futs)
        results = [f.result() for f in futs]
        raw_all = b"".join(p for p, _ in results)
        total_read_bytes = sum(rb for _, rb in results)
        return np.frombuffer(raw_all, dtype=self._blk_dtype, count=nb).copy(), total_read_bytes

    def _read_blocks_disk(self, blk_ids: np.ndarray) -> np.ndarray:
        """Coalesced (and QD=16 parallel for scattered runs) NVMe pread for sorted unique block IDs."""
        out, _ = self._read_blocks_disk_counted(blk_ids)
        return out

    def _append_cold(
        self,
        c_mx: mx.array,     # (M, d_c)
        pe_mx: mx.array,    # (M, d_pe)
        pos_mx: mx.array,   # (M,) int32
    ) -> None:
        m = int(c_mx.shape[0])
        if m == 0:
            return
        pos_i32 = np.array(pos_mx, dtype=np.int32).reshape(-1)

        if self._wht_bits > 0:
            from horizonkv.wht_quant import wht_quantize_any

            c_f32 = np.array(c_mx.astype(mx.float32), dtype=np.float32)
            pe_f32 = np.array(pe_mx.astype(mx.float32), dtype=np.float32)
            if self._mu_c is None:
                n_cal = min(m, 64)
                self._mu_c = c_f32[:n_cal].mean(axis=0, dtype=np.float64).astype(np.float32)
                self._mu_pe = pe_f32[:n_cal].mean(axis=0, dtype=np.float64).astype(np.float32)
            c_wht = wht_quantize_any(c_f32 - self._mu_c[None, :], bits=self._wht_bits)
            pe_wht = wht_quantize_any(pe_f32 - self._mu_pe[None, :], bits=self._wht_bits)

            if not self.is_disk:
                self._ensure_ram_cap(self._n_cold + m)
                s0, s1 = self._n_cold, self._n_cold + m
                self._ram_c_wht[s0:s1] = c_wht
                self._ram_pe_wht[s0:s1] = pe_wht
                self._ram_pos[s0:s1] = pos_i32
                self._n_cold = s1
                return

            B = self.box_block_size
            if self._tail_n > 0:
                tn = self._tail_n
                cw_all = np.concatenate([self._tail_c_wht[:tn], c_wht], axis=0)
                pw_all = np.concatenate([self._tail_pe_wht[:tn], pe_wht], axis=0)
                pos_all = np.concatenate([self._tail_pos[:tn], pos_i32], axis=0)
            else:
                cw_all, pw_all, pos_all = c_wht, pe_wht, pos_i32

            tot = int(cw_all.shape[0])
            nb = tot // B
            rem = tot % B
            if nb > 0:
                n_fl = nb * B
                self._write_blocks_disk_wht(
                    cw_all[:n_fl].reshape(nb, B, self._rc_wht),
                    pw_all[:n_fl].reshape(nb, B, self._rp_wht),
                    pos_all[:n_fl].reshape(nb, B),
                )
                if rem > 0:
                    self._tail_c_wht[:rem] = cw_all[n_fl:]
                    self._tail_pe_wht[:rem] = pw_all[n_fl:]
                    self._tail_pos[:rem] = pos_all[n_fl:]
            elif rem > 0:
                self._tail_c_wht[:rem] = cw_all
                self._tail_pe_wht[:rem] = pw_all
                self._tail_pos[:rem] = pos_all
            self._tail_n = rem
            self._n_cold = self._n_blocks * B + self._tail_n
            return

        c_i8, cs_f16 = _quant_int8_rows(c_mx)
        pe_i8, ps_f16 = _quant_int8_rows(pe_mx)

        if not self.is_disk:
            self._ensure_ram_cap(self._n_cold + m)
            s0, s1 = self._n_cold, self._n_cold + m
            self._ram_c[s0:s1] = c_i8
            self._ram_pe[s0:s1] = pe_i8
            self._ram_cs[s0:s1] = cs_f16
            self._ram_ps[s0:s1] = ps_f16
            self._ram_pos[s0:s1] = pos_i32
            self._n_cold = s1
            return

        B = self.box_block_size
        if self._tail_n > 0:
            tn = self._tail_n
            c_all = np.concatenate([self._tail_c[:tn], c_i8], axis=0)
            pe_all = np.concatenate([self._tail_pe[:tn], pe_i8], axis=0)
            cs_all = np.concatenate([self._tail_cs[:tn], cs_f16], axis=0)
            ps_all = np.concatenate([self._tail_ps[:tn], ps_f16], axis=0)
            pos_all = np.concatenate([self._tail_pos[:tn], pos_i32], axis=0)
        else:
            c_all, pe_all, cs_all, ps_all, pos_all = c_i8, pe_i8, cs_f16, ps_f16, pos_i32

        tot = int(c_all.shape[0])
        nb = tot // B
        rem = tot % B
        if nb > 0:
            n_fl = nb * B
            self._write_blocks_disk(
                c_all[:n_fl].reshape(nb, B, self.d_c),
                pe_all[:n_fl].reshape(nb, B, self.d_pe),
                cs_all[:n_fl].reshape(nb, B),
                ps_all[:n_fl].reshape(nb, B),
                pos_all[:n_fl].reshape(nb, B),
            )
            if rem > 0:
                self._tail_c[:rem] = c_all[n_fl:]
                self._tail_pe[:rem] = pe_all[n_fl:]
                self._tail_cs[:rem] = cs_all[n_fl:]
                self._tail_ps[:rem] = ps_all[n_fl:]
                self._tail_pos[:rem] = pos_all[n_fl:]
        elif rem > 0:
            self._tail_c[:rem] = c_all
            self._tail_pe[:rem] = pe_all
            self._tail_cs[:rem] = cs_all
            self._tail_ps[:rem] = ps_all
            self._tail_pos[:rem] = pos_all

        self._tail_n = rem
        self._n_cold = self._n_blocks * B + self._tail_n

    def _gather_cold_indices_counted(
        self,
        sel_idx: np.ndarray,  # sorted unique indices in [0, _n_cold)
        cached_blks: Optional[dict[int, np.ndarray]] = None,
    ) -> tuple[tuple[mx.array, mx.array], int]:
        """Gather & dequantize cold `(c_KV, k_pe)` tokens into GPU `self.dtype`, returning `(tensors, miss_bytes)`."""
        m = int(sel_idx.size)
        if m == 0:
            return (
                mx.zeros((0, self.d_c), dtype=self.dtype),
                mx.zeros((0, self.d_pe), dtype=self.dtype),
            ), 0
        miss_bytes = 0
        if self._wht_bits > 0:
            from horizonkv.wht_quant import wht_dequantize_any

            if not self.is_disk:
                cw = np.ascontiguousarray(self._ram_c_wht[sel_idx])
                pw = np.ascontiguousarray(self._ram_pe_wht[sel_idx])
            else:
                B = self.box_block_size
                n_disk_tok = self._n_blocks * B
                disk_mask = sel_idx < n_disk_tok
                disk_idx = sel_idx[disk_mask]
                tail_idx = sel_idx[~disk_mask] - n_disk_tok
                cw_l, pw_l = [], []
                if disk_idx.size > 0:
                    need_blks = np.unique(disk_idx // B).astype(np.int32)
                    cache = {} if cached_blks is None else cached_blks
                    miss = np.array([b for b in need_blks if int(b) not in cache], dtype=np.int32)
                    if miss.size > 0:
                        fetched, miss_bytes = self._read_blocks_disk_counted(miss)
                        for i, b in enumerate(miss.tolist()):
                            cache[b] = fetched[i]
                    blk_ids = disk_idx // B
                    tok_offs = disk_idx % B
                    md = int(disk_idx.size)
                    cwd = np.empty((md, self._rc_wht), dtype=np.uint8)
                    pwd = np.empty((md, self._rp_wht), dtype=np.uint8)
                    ptr = 0
                    for b in need_blks.tolist():
                        rec = cache[b]
                        end = ptr
                        while end < md and int(blk_ids[end]) == b:
                            end += 1
                        offs = tok_offs[ptr:end]
                        cwd[ptr:end] = rec["c_wht"][offs]
                        pwd[ptr:end] = rec["pe_wht"][offs]
                        ptr = end
                    cw_l.append(cwd)
                    pw_l.append(pwd)
                if tail_idx.size > 0:
                    cw_l.append(self._tail_c_wht[tail_idx])
                    pw_l.append(self._tail_pe_wht[tail_idx])
                cw = cw_l[0] if len(cw_l) == 1 else np.concatenate(cw_l, axis=0)
                pw = pw_l[0] if len(pw_l) == 1 else np.concatenate(pw_l, axis=0)

            c_dec = wht_dequantize_any(cw, dim=self.d_c, bits=self._wht_bits)
            pe_dec = wht_dequantize_any(pw, dim=self.d_pe, bits=self._wht_bits)
            if self._mu_c is not None:
                c_dec = c_dec + self._mu_c[None, :]
            if self._mu_pe is not None:
                pe_dec = pe_dec + self._mu_pe[None, :]
            return (mx.array(c_dec, dtype=self.dtype), mx.array(pe_dec, dtype=self.dtype)), miss_bytes

        if not self.is_disk:
            c_i8 = self._ram_c[sel_idx]
            pe_i8 = self._ram_pe[sel_idx]
            cs = self._ram_cs[sel_idx]
            ps = self._ram_ps[sel_idx]
        else:
            B = self.box_block_size
            n_disk_tok = self._n_blocks * B
            disk_mask = sel_idx < n_disk_tok
            disk_idx = sel_idx[disk_mask]
            tail_idx = sel_idx[~disk_mask] - n_disk_tok

            c_l, pe_l, cs_l, ps_l = [], [], [], []
            if disk_idx.size > 0:
                need_blks = np.unique(disk_idx // B).astype(np.int32)
                cache = {} if cached_blks is None else cached_blks
                miss = np.array([b for b in need_blks if int(b) not in cache], dtype=np.int32)
                if miss.size > 0:
                    fetched, miss_bytes = self._read_blocks_disk_counted(miss)
                    for i, b in enumerate(miss.tolist()):
                        cache[b] = fetched[i]
                blk_ids = disk_idx // B
                tok_offs = disk_idx % B
                md = int(disk_idx.size)
                cd = np.empty((md, self.d_c), dtype=np.int8)
                ped = np.empty((md, self.d_pe), dtype=np.int8)
                csd = np.empty((md,), dtype=np.float16)
                psd = np.empty((md,), dtype=np.float16)
                ptr = 0
                for b in need_blks.tolist():
                    rec = cache[b]
                    end = ptr
                    while end < md and int(blk_ids[end]) == b:
                        end += 1
                    offs = tok_offs[ptr:end]
                    cd[ptr:end] = rec["c"][offs]
                    ped[ptr:end] = rec["pe"][offs]
                    csd[ptr:end] = rec["cs"][offs]
                    psd[ptr:end] = rec["ps"][offs]
                    ptr = end
                c_l.append(cd)
                pe_l.append(ped)
                cs_l.append(csd)
                ps_l.append(psd)
            if tail_idx.size > 0:
                c_l.append(self._tail_c[tail_idx])
                pe_l.append(self._tail_pe[tail_idx])
                cs_l.append(self._tail_cs[tail_idx])
                ps_l.append(self._tail_ps[tail_idx])

            if len(c_l) == 1:
                c_i8, pe_i8, cs, ps = c_l[0], pe_l[0], cs_l[0], ps_l[0]
            else:
                c_i8 = np.concatenate(c_l, axis=0)
                pe_i8 = np.concatenate(pe_l, axis=0)
                cs = np.concatenate(cs_l, axis=0)
                ps = np.concatenate(ps_l, axis=0)

        c_mx = (mx.array(c_i8).astype(mx.float32) * mx.array(cs).astype(mx.float32)[:, None]).astype(self.dtype)
        pe_mx = (mx.array(pe_i8).astype(mx.float32) * mx.array(ps).astype(mx.float32)[:, None]).astype(self.dtype)
        return (c_mx, pe_mx), miss_bytes

    def _gather_cold_indices(
        self,
        sel_idx: np.ndarray,
        cached_blks: Optional[dict[int, np.ndarray]] = None,
    ) -> tuple[mx.array, mx.array]:
        """Gather & dequantize cold `(c_KV, k_pe)` tokens into GPU `self.dtype`."""
        res, _ = self._gather_cold_indices_counted(sel_idx, cached_blks=cached_blks)
        return res

    def _select_candidate_blocks_per_row_disk(
        self,
        qc_np: np.ndarray,   # (N_Q, d_c) float32
        qpe_np: np.ndarray,  # (N_Q, d_pe) float32
        top_blocks_per_q: int,
        chunk_blocks: int = 16384,
        q_batch: int = 256,
    ) -> tuple[np.ndarray, Optional[np.ndarray], int]:
        """Stage 1 in exact FP32: returns `(union_blocks, per_row_blocks_or_None, box_bytes_read)`."""
        nb = self._n_blocks
        nq = int(qc_np.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=np.int32), np.empty((nq, 0), dtype=np.int32), 0
        if top_blocks_per_q <= 0 or nb <= top_blocks_per_q:
            return np.arange(nb, dtype=np.int32), None, 0

        half = mx.array(0.5, dtype=mx.float32)
        c_dc = mx.array(float((self.d_c + 4) * (2.0 ** -22)), dtype=mx.float32)
        c_dpe = mx.array(float((self.d_pe + 4) * (2.0 ** -22)), dtype=mx.float32)
        k_ub = max(1, top_blocks_per_q // 2)
        k_mid = max(1, top_blocks_per_q - k_ub)
        top_ub_v: list[np.ndarray] = []
        top_ub_i: list[np.ndarray] = []
        top_md_v: list[np.ndarray] = []
        top_md_i: list[np.ndarray] = []
        xsz = self._disk_box_bytes
        box_bytes_read = 0

        for b0 in range(0, nb, chunk_blocks):
            b1 = min(b0 + chunk_blocks, nb)
            cnt = b1 - b0
            raw, rb = self._pread_box_range_plain(b0, cnt)
            box_bytes_read += rb
            if self.value_residual and b0 == 0 and cnt == nb:
                self._inflight_box_raw = (nb, raw)
            boxes = np.frombuffer(raw, dtype=self._box_dtype, count=cnt)

            c_min = mx.array(boxes["c_min"]).astype(mx.float32)
            c_max = mx.array(boxes["c_max"]).astype(mx.float32)
            pe_min = mx.array(boxes["pe_min"]).astype(mx.float32)
            pe_max = mx.array(boxes["pe_max"]).astype(mx.float32)
            cs = mx.array(boxes["c_scale"]).astype(mx.float32)
            ps = mx.array(boxes["pe_scale"]).astype(mx.float32)
            c_mid = (c_min + c_max) * half
            pe_mid = (pe_min + pe_max) * half
            c_abs_b = mx.maximum(mx.abs(c_min), mx.abs(c_max))
            pe_abs_b = mx.maximum(mx.abs(pe_min), mx.abs(pe_max))
            c_abs_norm = mx.sqrt(mx.sum(c_abs_b * c_abs_b, axis=-1)) * cs
            pe_abs_norm = mx.sqrt(mx.sum(pe_abs_b * pe_abs_b, axis=-1)) * ps

            ku_c = min(k_ub, cnt)
            km_c = min(k_mid, cnt)
            chunk_ub_v, chunk_ub_i, chunk_md_v, chunk_md_i = [], [], [], []
            for q0 in range(0, nq, q_batch):
                q1 = min(q0 + q_batch, nq)
                qc_mx = mx.array(qc_np[q0:q1], dtype=mx.float32)
                qpe_mx = mx.array(qpe_np[q0:q1], dtype=mx.float32)
                qc_pos, qc_neg = mx.maximum(qc_mx, 0.0), mx.minimum(qc_mx, 0.0)
                qpe_pos, qpe_neg = mx.maximum(qpe_mx, 0.0), mx.minimum(qpe_mx, 0.0)
                qc_norm = mx.sqrt(mx.sum(qc_mx * qc_mx, axis=-1))
                qpe_norm = mx.sqrt(mx.sum(qpe_mx * qpe_mx, axis=-1))

                # Channel A: Exact FP32 zero-underestimation upper bound + Higham rounding margin
                ub_c = (mx.matmul(qc_pos, c_max.T) + mx.matmul(qc_neg, c_min.T)) * cs[None, :]
                ub_pe = (mx.matmul(qpe_pos, pe_max.T) + mx.matmul(qpe_neg, pe_min.T)) * ps[None, :]
                ub_margin = (
                    c_dc * (qc_norm[:, None] * c_abs_norm[None, :])
                    + c_dpe * (qpe_norm[:, None] * pe_abs_norm[None, :])
                )
                ub = ub_c + ub_pe + ub_margin

                # Channel B: Box midpoint semantic centroid (zero extra NVMe bytes!)
                mid = (
                    mx.matmul(qc_mx, c_mid.T) * cs[None, :]
                    + mx.matmul(qpe_mx, pe_mid.T) * ps[None, :]
                )

                if ku_c >= cnt:
                    iu = mx.broadcast_to(mx.arange(cnt, dtype=mx.int32)[None, :], ub.shape)
                    vu = ub
                else:
                    iu = mx.argpartition(-ub, ku_c - 1, axis=1)[:, :ku_c]
                    vu = mx.take_along_axis(ub, iu, axis=1)
                if km_c >= cnt:
                    im = mx.broadcast_to(mx.arange(cnt, dtype=mx.int32)[None, :], mid.shape)
                    vm = mid
                else:
                    im = mx.argpartition(-mid, km_c - 1, axis=1)[:, :km_c]
                    vm = mx.take_along_axis(mid, im, axis=1)
                mx.eval(iu, vu, im, vm)
                chunk_ub_v.append(np.array(vu))
                chunk_ub_i.append(np.array(iu, dtype=np.int32) + b0)
                chunk_md_v.append(np.array(vm))
                chunk_md_i.append(np.array(im, dtype=np.int32) + b0)

            top_ub_v.append(chunk_ub_v[0] if len(chunk_ub_v) == 1 else np.concatenate(chunk_ub_v, axis=0))
            top_ub_i.append(chunk_ub_i[0] if len(chunk_ub_i) == 1 else np.concatenate(chunk_ub_i, axis=0))
            top_md_v.append(chunk_md_v[0] if len(chunk_md_v) == 1 else np.concatenate(chunk_md_v, axis=0))
            top_md_i.append(chunk_md_i[0] if len(chunk_md_i) == 1 else np.concatenate(chunk_md_i, axis=0))

        def _merge_2d(vs: list[np.ndarray], is_: list[np.ndarray], kf: int) -> np.ndarray:
            if len(vs) == 1:
                return is_[0]
            av = np.concatenate(vs, axis=1)
            ai = np.concatenate(is_, axis=1)
            k_take = min(kf, av.shape[1])
            part = np.argpartition(-av, k_take - 1, axis=1)[:, :k_take]
            return np.take_along_axis(ai, part, axis=1)

        cand_u = _merge_2d(top_ub_v, top_ub_i, k_ub)
        cand_m = _merge_2d(top_md_v, top_md_i, k_mid)
        per_row = np.concatenate([cand_u, cand_m], axis=1).astype(np.int32)
        union_blks = np.unique(per_row).astype(np.int32)
        return union_blks, per_row, box_bytes_read

    def _select_candidate_blocks_disk(
        self,
        qc_np: np.ndarray,   # (N_Q, d_c) float32
        qpe_np: np.ndarray,  # (N_Q, d_pe) float32
        top_blocks_per_q: int,
        chunk_blocks: int = 16384,
    ) -> np.ndarray:
        """Stage 1: Exact FP32 Dual-Channel Box-Bound U Midpoint-Centroid pruning over NVMe `.mla.box`."""
        union_blks, _, box_bytes = self._select_candidate_blocks_per_row_disk(
            qc_np, qpe_np, top_blocks_per_q=top_blocks_per_q, chunk_blocks=chunk_blocks
        )
        self.last_pread_box_bytes = box_bytes
        return union_blks

    def _select_seeds_and_expand(
        self,
        all_v: np.ndarray,  # (H, k) float32
        all_i: np.ndarray,  # (H, k) int32
        n: int,
        ttok: int,
        elo: int,
        ehi: int,
    ) -> np.ndarray:
        """Rank unique seed hits for a single query position and expand by [elo..ehi] within max_l4_tokens."""
        flat_i = all_i.reshape(-1)
        flat_v = all_v.reshape(-1)
        if flat_i.size == 0:
            return np.empty((0,), dtype=np.int32)
        order = np.argsort(-flat_v)
        flat_i = flat_i[order]
        span_w = max(1, (ehi - elo + 1)) if (elo < 0 or ehi > 0) else 1
        max_seeds = max(1, self.max_l4_tokens // span_w)
        if ttok > 0:
            max_seeds = min(ttok, max_seeds)
        _, first_pos = np.unique(flat_i, return_index=True)
        seeds = flat_i[np.sort(first_pos)][:max_seeds]

        if elo < 0 or ehi > 0:
            offsets = np.arange(elo, ehi + 1, dtype=np.int32)[None, :]
            sel = np.unique(np.clip(seeds[:, None] + offsets, 0, n - 1).reshape(-1)).astype(np.int32)
        else:
            sel = np.sort(seeds).astype(np.int32)

        if sel.size > self.max_l4_tokens:
            keep_seeds = seeds[: max(1, self.max_l4_tokens // span_w)]
            if elo < 0 or ehi > 0:
                offsets = np.arange(elo, ehi + 1, dtype=np.int32)[None, :]
                sel = np.unique(np.clip(keep_seeds[:, None] + offsets, 0, n - 1).reshape(-1)).astype(np.int32)
            else:
                sel = np.sort(keep_seeds).astype(np.int32)
        return sel

    def _score_stage2_f32(
        self,
        qc_np: np.ndarray,   # (N_Q, d_c) float32
        qpe_np: np.ndarray,  # (N_Q, d_pe) float32
        c_cand: np.ndarray,
        pe_cand: np.ndarray,
        cs_cand: Optional[np.ndarray],
        ps_cand: Optional[np.ndarray],
        gidx_cand: np.ndarray,
        kpq: int,
        chunk_toks: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Exact FP32 Stage-2 top-k scoring over candidate int8 or WHT latents (raw cross-chunk ranking, then global peak-shift)."""
        nc = int(c_cand.shape[0])
        qc_mx = mx.array(qc_np, dtype=mx.float32)
        qpe_mx = mx.array(qpe_np, dtype=mx.float32)
        is_wht = self._wht_bits > 0 and cs_cand is None
        qc_rot_mx = qpe_rot_mx = q_mu_bias_mx = None
        if is_wht:
            from horizonkv.wht_quant import rht_forward_any, wht_dequantize_any

            # Score directly in orthogonal RHT-rotated space: rotate the few queries ONCE
            # and unpack candidates with invert_rht=False (eliminates O(N D log D) inverse FWHTs!).
            qc_rot_mx = mx.array(rht_forward_any(qc_np), dtype=mx.float32)
            qpe_rot_mx = mx.array(rht_forward_any(qpe_np), dtype=mx.float32)
            bias_np = np.zeros((int(qc_np.shape[0]),), dtype=np.float32)
            if self._mu_c is not None:
                bias_np = bias_np + (qc_np @ self._mu_c)
            if self._mu_pe is not None:
                bias_np = bias_np + (qpe_np @ self._mu_pe)
            q_mu_bias_mx = mx.array(bias_np[:, None], dtype=mx.float32)
        top_vals: list[np.ndarray] = []
        top_idxs: list[np.ndarray] = []
        eff_chunk = min(chunk_toks, 4096) if is_wht else chunk_toks
        for s0 in range(0, nc, eff_chunk):
            s1 = min(s0 + eff_chunk, nc)
            if is_wht:
                c_rot = wht_dequantize_any(c_cand[s0:s1], dim=self.d_c, bits=self._wht_bits, invert_rht=False)
                pe_rot = wht_dequantize_any(pe_cand[s0:s1], dim=self.d_pe, bits=self._wht_bits, invert_rht=False)
                assert qc_rot_mx is not None and qpe_rot_mx is not None and q_mu_bias_mx is not None
                lg = (
                    mx.matmul(qc_rot_mx, mx.array(c_rot, dtype=mx.float32).T)
                    + mx.matmul(qpe_rot_mx, mx.array(pe_rot, dtype=mx.float32).T)
                    + q_mu_bias_mx
                )
            else:
                c_blk = mx.array(c_cand[s0:s1]).astype(mx.float32)
                pe_blk = mx.array(pe_cand[s0:s1]).astype(mx.float32)
                assert cs_cand is not None and ps_cand is not None
                cs_blk = mx.array(cs_cand[s0:s1]).astype(mx.float32)
                ps_blk = mx.array(ps_cand[s0:s1]).astype(mx.float32)

                # Rank chunks using RAW un-normalized dot-product logits (never subtract per-chunk max!)
                lg = (
                    mx.matmul(qc_mx, c_blk.T) * cs_blk[None, :]
                    + mx.matmul(qpe_mx, pe_blk.T) * ps_blk[None, :]
                )
            k_c = min(kpq, s1 - s0)
            if k_c >= s1 - s0:
                idx_c = mx.broadcast_to(mx.arange(s1 - s0, dtype=mx.int32)[None, :], lg.shape)
                val_c = lg
            else:
                idx_c = mx.argpartition(-lg, k_c - 1, axis=1)[:, :k_c]
                val_c = mx.take_along_axis(lg, idx_c, axis=1)
            mx.eval(idx_c, val_c)
            top_vals.append(np.array(val_c, dtype=np.float32))
            top_idxs.append(gidx_cand[np.array(idx_c, dtype=np.int32) + s0])

        if len(top_vals) == 1:
            best_v, best_i = top_vals[0], top_idxs[0]
        else:
            all_v = np.concatenate(top_vals, axis=1)
            all_i = np.concatenate(top_idxs, axis=1)
            k_f = min(kpq, all_v.shape[1])
            part = np.argpartition(-all_v, k_f - 1, axis=1)[:, :k_f]
            best_v = np.take_along_axis(all_v, part, axis=1)
            best_i = np.take_along_axis(all_i, part, axis=1)

        # Normalize per query row using GLOBAL max across all chunks for cross-head seed union
        if best_v.shape[1] > 0:
            best_v = best_v - best_v.max(axis=1, keepdims=True)
        return best_v, best_i

    def compute_pruned_latent_residual(
        self,
        q_abs: mx.array,               # (B, H, 1, d_c) or (H, 1, d_c) or (H, d_c)
        q_pe: mx.array,                # (B, H, 1, d_pe) or (H, 1, d_pe) or (H, d_pe)
        scale: float,
        fetched_cold_idx: Optional[np.ndarray] = None,
        *,
        chunk_blocks: int = 16384,
    ) -> Optional[tuple[mx.array, mx.array, mx.array, mx.array]]:
        """Compute Zero-Drop Latent Moment Residual `(c_res, pe_res, log_z_res, log_n_eff)` from pruned cold blocks.

        Uses 0 B extra storage in absorbed MLA: every pruned block's latent midpoint
        `0.5 * (c_min + c_max) * c_scale` and rotary midpoint `0.5 * (pe_min + pe_max) * pe_scale`
        already reside in `.mla.box`. Excludes any block containing at least one fetched token
        (zero double-counting and zero outlier-midpoint pull).
        """
        B = self.box_block_size
        nb = self._n_blocks if self.is_disk else (self._n_cold // B)
        if nb <= 0:
            return None

        sel = self._last_sel_cold_idx if fetched_cold_idx is None else fetched_cold_idx
        is_fetched_blk = np.zeros((nb,), dtype=bool)
        if sel is not None and sel.size > 0:
            b_hit = sel // B
            b_hit = b_hit[(b_hit >= 0) & (b_hit < nb)]
            if b_hit.size > 0:
                is_fetched_blk[b_hit] = True
        n_pruned_blks = int((~is_fetched_blk).sum())
        if n_pruned_blks <= 0:
            return None

        qc = np.array(q_abs.astype(mx.float32), dtype=np.float32).reshape(-1, self.d_c)
        qp = np.array(q_pe.astype(mx.float32), dtype=np.float32).reshape(-1, self.d_pe)
        H = int(qc.shape[0])
        sc = float(scale)

        m_run = np.full((H,), -np.inf, dtype=np.float64)
        z_run = np.zeros((H,), dtype=np.float64)
        num_c = np.zeros((H, self.d_c), dtype=np.float64)
        num_pe = np.zeros((H, self.d_pe), dtype=np.float64)

        def _accum_chunk(c_mid_f32: np.ndarray, pe_mid_f32: np.ndarray) -> None:
            nonlocal m_run, z_run, num_c, num_pe
            if c_mid_f32.shape[0] == 0:
                return
            s_mat = (qc @ c_mid_f32.T + qp @ pe_mid_f32.T).astype(np.float64) * sc
            m_c = s_mat.max(axis=1)
            m_new = np.maximum(m_run, m_c)
            alpha = np.where(np.isfinite(m_run), np.exp(np.clip(m_run - m_new, -700.0, 0.0)), 0.0)
            w = float(B) * np.exp(np.clip(s_mat - m_new[:, None], -700.0, 0.0))
            z_run = z_run * alpha + w.sum(axis=1)
            num_c = num_c * alpha[:, None] + w @ c_mid_f32.astype(np.float64)
            num_pe = num_pe * alpha[:, None] + w @ pe_mid_f32.astype(np.float64)
            m_run = m_new

        if self.is_disk:
            inflight = self._inflight_box_raw
            if inflight is not None and inflight[0] == nb:
                raw_all = inflight[1]
                boxes_all = np.frombuffer(raw_all, dtype=self._box_dtype, count=nb)
                keep = ~is_fetched_blk
                if np.any(keep):
                    bx = boxes_all[keep]
                    c_mid = 0.5 * (bx["c_min"].astype(np.float32) + bx["c_max"].astype(np.float32)) * bx["c_scale"].astype(np.float32)[:, None]
                    pe_mid = 0.5 * (bx["pe_min"].astype(np.float32) + bx["pe_max"].astype(np.float32)) * bx["pe_scale"].astype(np.float32)[:, None]
                    _accum_chunk(c_mid, pe_mid)
            else:
                for b0 in range(0, nb, chunk_blocks):
                    b1 = min(b0 + chunk_blocks, nb)
                    keep = ~is_fetched_blk[b0:b1]
                    if not np.any(keep):
                        continue
                    raw, _ = self._pread_box_range_plain(b0, b1 - b0)
                    bx = np.frombuffer(raw, dtype=self._box_dtype, count=b1 - b0)[keep]
                    c_mid = 0.5 * (bx["c_min"].astype(np.float32) + bx["c_max"].astype(np.float32)) * bx["c_scale"].astype(np.float32)[:, None]
                    pe_mid = 0.5 * (bx["pe_min"].astype(np.float32) + bx["pe_max"].astype(np.float32)) * bx["pe_scale"].astype(np.float32)[:, None]
                    _accum_chunk(c_mid, pe_mid)
        else:
            from horizonkv.wht_quant import wht_dequantize_any

            for b0 in range(0, nb, 2048):
                b1 = min(b0 + 2048, nb)
                keep = ~is_fetched_blk[b0:b1]
                if not np.any(keep):
                    continue
                cnt = b1 - b0
                t0, t1 = b0 * B, b1 * B
                if self._wht_bits > 0:
                    cf = wht_dequantize_any(self._ram_c_wht[t0:t1], dim=self.d_c, bits=self._wht_bits)
                    pf = wht_dequantize_any(self._ram_pe_wht[t0:t1], dim=self.d_pe, bits=self._wht_bits)
                    if self._mu_c is not None:
                        cf = cf + self._mu_c[None, :]
                    if self._mu_pe is not None:
                        pf = pf + self._mu_pe[None, :]
                else:
                    cf = self._ram_c[t0:t1].astype(np.float32) * self._ram_cs[t0:t1].astype(np.float32)[:, None]
                    pf = self._ram_pe[t0:t1].astype(np.float32) * self._ram_ps[t0:t1].astype(np.float32)[:, None]
                c_b = cf.reshape(cnt, B, self.d_c)[keep]
                p_b = pf.reshape(cnt, B, self.d_pe)[keep]
                c_mid = c_b.mean(axis=1)
                pe_mid = p_b.mean(axis=1)
                _accum_chunk(c_mid, pe_mid)

        valid = z_run > 0.0
        if not np.any(valid):
            return None
        safe_z = np.where(valid, z_run, 1.0)
        c_res_np = np.where(valid[:, None], num_c / safe_z[:, None], 0.0).astype(np.float32)
        pe_res_np = np.where(valid[:, None], num_pe / safe_z[:, None], 0.0).astype(np.float32)
        log_z_np = np.where(valid, m_run + np.log(safe_z), -np.inf).astype(np.float32)

        # RoPE-invariant content-only Gibbs calibration (v0.8.0): anchors log_neff against
        # q_abs . c_res at t0 so intermediate decode steps (ri > 1) recalibrate smoothly without
        # rotary phase oscillation from a fixed pe_res centroid.
        s_c0 = np.sum(qc.astype(np.float64) * c_res_np.astype(np.float64), axis=-1) * sc
        log_neff_np = np.where(valid, log_z_np.astype(np.float64) - s_c0, -np.inf).astype(np.float32)
        return (
            mx.array(c_res_np, dtype=mx.float32),
            mx.array(pe_res_np, dtype=mx.float32),
            mx.array(log_z_np, dtype=mx.float32),
            mx.array(log_neff_np, dtype=mx.float32),
        )

    def get_active_latent_residual(
        self,
        q_abs: mx.array,  # (B, H, 1, d_c) or (H, 1, d_c)
        q_pe: mx.array,   # (B, H, 1, d_pe) or (H, 1, d_pe)
        scale: float,
    ) -> Optional[tuple[mx.array, mx.array]]:
        """Return `(c_res, log_z_res)` for the current `L == 1` step (exact on refresh, RoPE-invariant Gibbs between refreshes)."""
        if not self.value_residual or self._n_cold <= 0:
            return None
        if self._dec_res_fresh or self._dec_res_c is None:
            res = self.compute_pruned_latent_residual(q_abs, q_pe, scale=scale)
            self._inflight_box_raw = None
            if res is None:
                self._dec_res_c = None
                self._dec_res_pe = None
                self._dec_res_log_z = None
                self._dec_res_log_neff = None
                self._dec_res_fresh = False
                return None
            c_res, pe_res, log_z, log_neff = res
            if self.refresh_interval > 1:
                self._dec_res_c = c_res
                self._dec_res_pe = pe_res
                self._dec_res_log_z = log_z
                self._dec_res_log_neff = log_neff
                self._dec_res_scale = float(scale)
            self._dec_res_fresh = False
            return c_res, log_z

        # Intermediate decode step between refreshes: 0 extra NVMe I/O via RoPE-invariant content Gibbs recalibration!
        if self._dec_res_c is None or self._dec_res_log_neff is None:
            return None
        qc = q_abs.astype(mx.float32).reshape(-1, self.d_c)
        s_t = mx.sum(qc * self._dec_res_c, axis=-1) * float(scale)
        log_z_t = self._dec_res_log_neff + s_t
        return self._dec_res_c, log_z_t

    def query_cold_with_mask(
        self,
        q_nope_abs: mx.array,  # (H, S, d_c) or (N_Q, d_c)
        q_pe: mx.array,        # (H, S, d_pe) or (N_Q, d_pe)
        *,
        k_per_q: Optional[int] = None,
        top_tokens: Optional[int] = None,
        expand_lo: Optional[int] = None,
        expand_hi: Optional[int] = None,
        chunk_toks: int = 16384,
    ) -> tuple[mx.array, mx.array, np.ndarray]:
        """Exact FP32 box-bound pruning + shared NVMe pread + strictly causal per-query `(S, K_cold)` mask."""
        self.last_pread_box_bytes = 0
        self.last_pread_cand_bytes = 0
        self.last_pread_span_bytes = 0
        self.last_pread_total_bytes = 0

        is_3d = q_nope_abs.ndim == 3
        H_q = int(q_nope_abs.shape[0])
        S = int(q_nope_abs.shape[1]) if is_3d else 1

        n = self._n_cold
        if n == 0 or S == 0:
            return (
                mx.zeros((0, self.d_c), dtype=self.dtype),
                mx.zeros((0, self.d_pe), dtype=self.dtype),
                np.zeros((S, 0), dtype=bool),
            )

        kpq = self.k_per_query if k_per_q is None else int(k_per_q)
        ttok = self.top_tokens if top_tokens is None else int(top_tokens)
        elo = self.expand_lo if expand_lo is None else int(expand_lo)
        ehi = self.expand_hi if expand_hi is None else int(expand_hi)

        eff_fast_budget = min(ttok if ttok > 0 else kpq, self.max_l4_tokens)
        self._inflight_box_raw = None
        if n <= eff_fast_budget:
            all_idx = np.arange(n, dtype=np.int32)
            (lc, lpe), cand_b = self._gather_cold_indices_counted(all_idx)
            self._last_cold_pos = mx.array(all_idx + self.sink, dtype=mx.int32)
            self._last_sel_cold_idx = all_idx
            self.last_pread_cand_bytes = cand_b
            self.last_pread_total_bytes = cand_b
            return lc, lpe, np.ones((S, n), dtype=bool)

        qc_raw = np.array(q_nope_abs.astype(mx.float32))
        qpe_raw = np.array(q_pe.astype(mx.float32))
        qc_np = qc_raw.reshape(-1, self.d_c)
        qpe_np = qpe_raw.reshape(-1, self.d_pe)

        if S == 1:
            blk_cache: Optional[dict[int, np.ndarray]] = None
            box_bytes = cand_bytes = 0
            cs_cand: Optional[np.ndarray] = None
            ps_cand: Optional[np.ndarray] = None
            if self.is_disk:
                B = self.box_block_size
                top_b = max(self.box_top_blocks, 2 * kpq, (ttok + B - 1) // B * 2) if self.box_top_blocks > 0 else 0
                cand_blks, _, box_bytes = self._select_candidate_blocks_per_row_disk(
                    qc_np, qpe_np, top_blocks_per_q=top_b
                )
                blks_data, cand_bytes = self._read_blocks_disk_counted(cand_blks)
                blk_cache = {int(b): blks_data[i] for i, b in enumerate(cand_blks.tolist())}

                c_parts, pe_parts, cs_parts, ps_parts, gidx_parts = [], [], [], [], []
                if cand_blks.size > 0:
                    if self._wht_bits > 0:
                        c_parts.append(blks_data["c_wht"].reshape(-1, self._rc_wht))
                        pe_parts.append(blks_data["pe_wht"].reshape(-1, self._rp_wht))
                    else:
                        c_parts.append(blks_data["c"].reshape(-1, self.d_c))
                        pe_parts.append(blks_data["pe"].reshape(-1, self.d_pe))
                        cs_parts.append(blks_data["cs"].reshape(-1))
                        ps_parts.append(blks_data["ps"].reshape(-1))
                    gidx_parts.append((cand_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1))
                if self._tail_n > 0:
                    tn = self._tail_n
                    if self._wht_bits > 0:
                        c_parts.append(self._tail_c_wht[:tn])
                        pe_parts.append(self._tail_pe_wht[:tn])
                    else:
                        c_parts.append(self._tail_c[:tn])
                        pe_parts.append(self._tail_pe[:tn])
                        cs_parts.append(self._tail_cs[:tn])
                        ps_parts.append(self._tail_ps[:tn])
                    gidx_parts.append(np.arange(self._n_blocks * B, n, dtype=np.int32))
                c_cand = c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts, axis=0)
                pe_cand = pe_parts[0] if len(pe_parts) == 1 else np.concatenate(pe_parts, axis=0)
                if self._wht_bits == 0:
                    cs_cand = cs_parts[0] if len(cs_parts) == 1 else np.concatenate(cs_parts, axis=0)
                    ps_cand = ps_parts[0] if len(ps_parts) == 1 else np.concatenate(ps_parts, axis=0)
                gidx_cand = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
            else:
                if self._wht_bits > 0:
                    c_cand, pe_cand = self._ram_c_wht[:n], self._ram_pe_wht[:n]
                else:
                    c_cand, pe_cand = self._ram_c[:n], self._ram_pe[:n]
                    cs_cand, ps_cand = self._ram_cs[:n], self._ram_ps[:n]
                gidx_cand = np.arange(n, dtype=np.int32)

            if int(c_cand.shape[0]) == 0:
                self._last_sel_cold_idx = np.empty((0,), dtype=np.int32)
                self.last_pread_box_bytes = box_bytes
                self.last_pread_cand_bytes = cand_bytes
                self.last_pread_total_bytes = box_bytes + cand_bytes
                return (
                    mx.zeros((0, self.d_c), dtype=self.dtype),
                    mx.zeros((0, self.d_pe), dtype=self.dtype),
                    np.zeros((1, 0), dtype=bool),
                )

            all_v, all_i = self._score_stage2_f32(
                qc_np, qpe_np, c_cand, pe_cand, cs_cand, ps_cand, gidx_cand, kpq, chunk_toks
            )
            sel = self._select_seeds_and_expand(all_v, all_i, n, ttok, elo, ehi)
            (lc, lpe), span_bytes = self._gather_cold_indices_counted(sel, cached_blks=blk_cache)
            self._last_cold_pos = mx.array(sel + self.sink, dtype=mx.int32)
            self._last_sel_cold_idx = sel
            self.last_pread_box_bytes = box_bytes
            self.last_pread_cand_bytes = cand_bytes
            self.last_pread_span_bytes = span_bytes
            self.last_pread_total_bytes = box_bytes + cand_bytes + span_bytes
            return lc, lpe, np.ones((1, int(sel.size)), dtype=bool)

        # Multi-query (S > 1): shared NVMe box scan + shared NVMe block pread,
        # then strictly isolated per-query-token candidate selection + exact (S, K_union) boolean mask!
        qc_3d = qc_raw.reshape(H_q, S, self.d_c)
        qpe_3d = qpe_raw.reshape(H_q, S, self.d_pe)
        blk_cache = None
        box_bytes = cand_bytes = 0
        sel_per_s: list[np.ndarray] = []

        if self.is_disk:
            B = self.box_block_size
            top_b = max(self.box_top_blocks, 2 * kpq, (ttok + B - 1) // B * 2) if self.box_top_blocks > 0 else 0
            cand_blks, per_row_blks, box_bytes = self._select_candidate_blocks_per_row_disk(
                qc_np, qpe_np, top_blocks_per_q=top_b
            )
            blks_data, cand_bytes = self._read_blocks_disk_counted(cand_blks)
            blk_cache = {int(b): blks_data[i] for i, b in enumerate(cand_blks.tolist())}
            per_s_blks_list: Optional[list[np.ndarray]] = None
            if per_row_blks is not None:
                pr3 = per_row_blks.reshape(H_q, S, -1)
                per_s_blks_list = [np.unique(pr3[:, s, :]).astype(np.int32) for s in range(S)]

            for s in range(S):
                s_blks = cand_blks if per_s_blks_list is None else per_s_blks_list[s]
                c_parts, pe_parts, cs_parts, ps_parts, gidx_parts = [], [], [], [], []
                if s_blks.size > 0:
                    b_pos = np.searchsorted(cand_blks, s_blks)
                    sub_blks = blks_data[b_pos]
                    if self._wht_bits > 0:
                        c_parts.append(sub_blks["c_wht"].reshape(-1, self._rc_wht))
                        pe_parts.append(sub_blks["pe_wht"].reshape(-1, self._rp_wht))
                    else:
                        c_parts.append(sub_blks["c"].reshape(-1, self.d_c))
                        pe_parts.append(sub_blks["pe"].reshape(-1, self.d_pe))
                        cs_parts.append(sub_blks["cs"].reshape(-1))
                        ps_parts.append(sub_blks["ps"].reshape(-1))
                    gidx_parts.append((s_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1))
                if self._tail_n > 0:
                    tn = self._tail_n
                    if self._wht_bits > 0:
                        c_parts.append(self._tail_c_wht[:tn])
                        pe_parts.append(self._tail_pe_wht[:tn])
                    else:
                        c_parts.append(self._tail_c[:tn])
                        pe_parts.append(self._tail_pe[:tn])
                        cs_parts.append(self._tail_cs[:tn])
                        ps_parts.append(self._tail_ps[:tn])
                    gidx_parts.append(np.arange(self._n_blocks * B, n, dtype=np.int32))
                if not c_parts:
                    sel_per_s.append(np.empty((0,), dtype=np.int32))
                    continue
                c_c = c_parts[0] if len(c_parts) == 1 else np.concatenate(c_parts, axis=0)
                pe_c = pe_parts[0] if len(pe_parts) == 1 else np.concatenate(pe_parts, axis=0)
                cs_c = None if self._wht_bits > 0 else (cs_parts[0] if len(cs_parts) == 1 else np.concatenate(cs_parts, axis=0))
                ps_c = None if self._wht_bits > 0 else (ps_parts[0] if len(ps_parts) == 1 else np.concatenate(ps_parts, axis=0))
                gi_c = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
                sv, si = self._score_stage2_f32(
                    qc_3d[:, s, :], qpe_3d[:, s, :], c_c, pe_c, cs_c, ps_c, gi_c, kpq, chunk_toks
                )
                sel_per_s.append(self._select_seeds_and_expand(sv, si, n, ttok, elo, ehi))
        else:
            if self._wht_bits > 0:
                all_v, all_i = self._score_stage2_f32(
                    qc_np, qpe_np, self._ram_c_wht[:n], self._ram_pe_wht[:n],
                    None, None, np.arange(n, dtype=np.int32), kpq, chunk_toks
                )
            else:
                all_v, all_i = self._score_stage2_f32(
                    qc_np, qpe_np, self._ram_c[:n], self._ram_pe[:n],
                    self._ram_cs[:n], self._ram_ps[:n], np.arange(n, dtype=np.int32), kpq, chunk_toks
                )
            av3 = all_v.reshape(H_q, S, -1)
            ai3 = all_i.reshape(H_q, S, -1)
            for s in range(S):
                sel_per_s.append(self._select_seeds_and_expand(av3[:, s, :], ai3[:, s, :], n, ttok, elo, ehi))

        non_empty = [ss for ss in sel_per_s if ss.size > 0]
        if not non_empty:
            self._last_sel_cold_idx = np.empty((0,), dtype=np.int32)
            self.last_pread_box_bytes = box_bytes
            self.last_pread_cand_bytes = cand_bytes
            self.last_pread_total_bytes = box_bytes + cand_bytes
            return (
                mx.zeros((0, self.d_c), dtype=self.dtype),
                mx.zeros((0, self.d_pe), dtype=self.dtype),
                np.zeros((S, 0), dtype=bool),
            )

        sel_union = np.unique(np.concatenate(non_empty)).astype(np.int32)
        (lc, lpe), span_bytes = self._gather_cold_indices_counted(sel_union, cached_blks=blk_cache)
        self._last_cold_pos = mx.array(sel_union + self.sink, dtype=mx.int32)
        self._last_sel_cold_idx = sel_union
        cold_mask = np.zeros((S, int(sel_union.size)), dtype=bool)
        for s, ss in enumerate(sel_per_s):
            if ss.size > 0:
                cold_mask[s, np.searchsorted(sel_union, ss)] = True

        self.last_pread_box_bytes = box_bytes
        self.last_pread_cand_bytes = cand_bytes
        self.last_pread_span_bytes = span_bytes
        self.last_pread_total_bytes = box_bytes + cand_bytes + span_bytes
        return lc, lpe, cold_mask

    def query_cold(
        self,
        q_nope_abs: mx.array,  # (H, L_q, d_c) or (N_Q, d_c)
        q_pe: mx.array,        # (H, L_q, d_pe) or (N_Q, d_pe)
        *,
        k_per_q: Optional[int] = None,
        top_tokens: Optional[int] = None,
        expand_lo: Optional[int] = None,
        expand_hi: Optional[int] = None,
        chunk_toks: int = 16384,
    ) -> tuple[mx.array, mx.array]:
        """Exact FP32 box-bound pruning + coalesced NVMe pread + exact int8 top-K union + [-1..+4] span expansion."""
        lc, lpe, _ = self.query_cold_with_mask(
            q_nope_abs,
            q_pe,
            k_per_q=k_per_q,
            top_tokens=top_tokens,
            expand_lo=expand_lo,
            expand_hi=expand_hi,
            chunk_toks=chunk_toks,
        )
        return lc, lpe

    # --- Public update / attend / truncate ---

    def _spill_overflow(
        self,
        comb_c: mx.array,
        comb_pe: mx.array,
        comb_pos: mx.array,
        *,
        clear_dec: bool = True,
    ) -> None:
        """Keep L1_hot strictly O(1) and spill exiting tokens (>= sink) into L4 in clean B-blocks."""
        n_comb = int(comb_pos.shape[0])
        if n_comb <= self.hot_window:
            self.hot_c = mx.contiguous(comb_c)
            self.hot_pe = mx.contiguous(comb_pe)
            self.hot_pos = mx.contiguous(comb_pos)
            self.hot_start = int(comb_pos[0].item()) if n_comb > 0 else self.offset
            return

        n_avail = n_comb - self.hot_window
        avail_pos = comb_pos[:n_avail]
        n_sink_skip = int(mx.sum(avail_pos < self.sink).item())
        n_cold_avail = n_avail - n_sink_skip

        if self.is_disk:
            B = self.box_block_size
            # Spill full B-token blocks so _tail_n == 0 -> host_bytes() == 0 B!
            if n_cold_avail + self._tail_n >= B:
                n_cold_spill = ((n_cold_avail + self._tail_n) // B) * B - self._tail_n
                n_exit = n_sink_skip + n_cold_spill
            elif n_sink_skip > 0 and n_comb > self.hot_window + B:
                n_cold_spill = 0
                n_exit = n_sink_skip
            else:
                # Keep < B slack in L1_hot until a full B-token NVMe block forms
                self.hot_c = mx.contiguous(comb_c)
                self.hot_pe = mx.contiguous(comb_pe)
                self.hot_pos = mx.contiguous(comb_pos)
                self.hot_start = int(comb_pos[0].item())
                return
        else:
            n_cold_spill = n_cold_avail
            n_exit = n_avail

        if n_cold_spill > 0:
            self._append_cold(
                comb_c[n_sink_skip : n_sink_skip + n_cold_spill],
                comb_pe[n_sink_skip : n_sink_skip + n_cold_spill],
                comb_pos[n_sink_skip : n_sink_skip + n_cold_spill],
            )
            if clear_dec:
                self._clear_dec_state()

        self.hot_c = mx.contiguous(comb_c[n_exit:])
        self.hot_pe = mx.contiguous(comb_pe[n_exit:])
        self.hot_pos = mx.contiguous(comb_pos[n_exit:])
        self.hot_start = int(self.hot_pos[0].item()) if int(self.hot_pos.shape[0]) > 0 else self.offset

    def update(self, c_kv: mx.array, k_pe: mx.array) -> None:
        """Append new `(c_KV, k_pe)` tokens into L0 / L1_hot / L4 without running attention."""
        if c_kv.ndim not in (2, 3, 4) or k_pe.ndim != c_kv.ndim:
            raise ValueError(
                f"HorizonMLACache.update expects matching 2D/3D/4D (c_kv, k_pe), "
                f"got shapes {tuple(c_kv.shape)} and {tuple(k_pe.shape)}."
            )
        if c_kv.ndim == 4:
            if int(c_kv.shape[0]) != 1 or int(k_pe.shape[0]) != 1:
                raise ValueError(
                    f"HorizonMLACache.update supports batch_size == 1 only; got {int(c_kv.shape[0])} / {int(k_pe.shape[0])}."
                )
            if int(c_kv.shape[1]) != 1 or int(k_pe.shape[1]) != 1:
                raise ValueError(
                    f"HorizonMLACache.update expects 1 latent head on dim 1; got {int(c_kv.shape[1])} / {int(k_pe.shape[1])}."
                )
            c_2 = c_kv[0, 0]
            pe_2 = k_pe[0, 0]
        elif c_kv.ndim == 3:
            if int(c_kv.shape[0]) != 1 or int(k_pe.shape[0]) != 1:
                raise ValueError(
                    f"HorizonMLACache.update supports batch_size == 1 only; got {int(c_kv.shape[0])} / {int(k_pe.shape[0])}."
                )
            c_2 = c_kv[0]
            pe_2 = k_pe[0]
        else:
            c_2 = c_kv
            pe_2 = k_pe

        if int(c_2.shape[-1]) != self.d_c or int(pe_2.shape[-1]) != self.d_pe:
            raise ValueError(
                f"HorizonMLACache.update dim mismatch: expected (d_c={self.d_c}, d_pe={self.d_pe}), "
                f"got ({int(c_2.shape[-1])}, {int(pe_2.shape[-1])})."
            )
        if int(c_2.shape[0]) != int(pe_2.shape[0]):
            raise ValueError(
                f"HorizonMLACache.update length mismatch: c_kv={int(c_2.shape[0])} != k_pe={int(pe_2.shape[0])}."
            )

        L = int(c_2.shape[0])
        if L == 0:
            return
        t0 = self.offset
        c_s = c_2.astype(self.dtype)
        pe_s = pe_2.astype(self.dtype)
        q_pos = mx.arange(t0, t0 + L, dtype=mx.int32)

        # Update L0 sinks
        if t0 < self.sink:
            take = min(self.sink - t0, L)
            parts_c = []
            parts_pe = []
            if t0 > 0:
                parts_c.append(self.sink_c[:t0])
                parts_pe.append(self.sink_pe[:t0])
            parts_c.append(c_s[:take])
            parts_pe.append(pe_s[:take])
            rem = self.sink - (t0 + take)
            if rem > 0:
                parts_c.append(self.sink_c[t0 + take :])
                parts_pe.append(self.sink_pe[t0 + take :])
            self.sink_c = mx.contiguous(mx.concatenate(parts_c, axis=0))
            self.sink_pe = mx.contiguous(mx.concatenate(parts_pe, axis=0))
            self.n_sink = min(self.sink, t0 + take)

        # Append to L1_hot and spill overflow into L4
        if int(self.hot_pos.shape[0]) > 0:
            comb_c = mx.concatenate([self.hot_c, c_s], axis=0)
            comb_pe = mx.concatenate([self.hot_pe, pe_s], axis=0)
            comb_pos = mx.concatenate([self.hot_pos, q_pos], axis=0)
        else:
            comb_c, comb_pe, comb_pos = c_s, pe_s, q_pos

        self.offset = t0 + L
        # Always invalidate cached single-token decode working set on multi-token turns
        # even if L < B did not trigger a disk block spill!
        if L > 1:
            self._clear_dec_state()
        self._spill_overflow(comb_c, comb_pe, comb_pos, clear_dec=(L > 1 or self.refresh_interval <= 1))
        mx.eval(self.sink_c, self.sink_pe, self.hot_c, self.hot_pe, self.hot_pos)

    def fetch_active_latents(
        self,
        q_nope_abs_or_fn: Any,  # mx.array (B, H, L, d_c) OR lazy callable () -> mx.array
        q_pe: mx.array,         # (B, H, L, d_pe)
        c_cur: mx.array,        # (L, d_c)
        pe_cur: mx.array,       # (L, d_pe)
        *,
        query_l4: bool = True,
        return_mask: bool = False,
        return_positions: bool = False,
    ) -> Any:
        """Assemble compact disjoint `(K_c, K_pe)` over L0 U L4_paged U L1_hot U current.

        When `return_mask=True`, returns `(K_c, K_pe, attn_mask)` (or `(K_c, K_pe, attn_mask, K_pos)`
        if `return_positions=True`) where `attn_mask` is `None` for `L == 1` and an exact
        `(1, 1, L, K_total)` boolean causal + per-query cold candidate mask for `L > 1`.
        """
        L = int(c_cur.shape[0])
        c_parts: list[mx.array] = []
        pe_parts: list[mx.array] = []
        pos_parts: list[mx.array] = []
        mask_parts: list[mx.array] = []

        # 1. L0 sinks strictly older than L1_hot (100% disjoint)
        dedupe_cut = self.hot_start
        sk_lim = min(self.n_sink, dedupe_cut)
        if sk_lim > 0:
            c_parts.append(self.sink_c[:sk_lim])
            pe_parts.append(self.sink_pe[:sk_lim])
            if return_positions:
                pos_parts.append(mx.arange(sk_lim, dtype=mx.int32))
            if return_mask and L > 1:
                mask_parts.append(mx.ones((L, sk_lim), dtype=mx.bool_))

        # 2. L4 cold archive demand-paging (tokens strictly in [sink .. hot_start))
        if query_l4 and self._n_cold > 0:
            if L == 1:
                if self._dec_c is None or self._dec_age >= self.refresh_interval:
                    q_abs = q_nope_abs_or_fn() if callable(q_nope_abs_or_fn) else q_nope_abs_or_fn
                    lc, lpe, _ = self.query_cold_with_mask(q_abs[0], q_pe[0])
                    lpos = self._last_cold_pos
                    mx.eval(lc, lpe)
                    if self.refresh_interval > 1:
                        self._dec_c = lc
                        self._dec_pe = lpe
                        self._dec_pos = lpos
                        self._dec_age = 1
                    else:
                        self._dec_c = None
                        self._dec_pe = None
                        self._dec_pos = None
                        self._dec_age = 0
                    self._dec_res_fresh = True
                    c_l4, pe_l4, pos_l4 = lc, lpe, lpos
                else:
                    self._dec_age += 1
                    self._dec_res_fresh = False
                    c_l4, pe_l4, pos_l4 = self._dec_c, self._dec_pe, self._dec_pos
                if c_l4 is not None and int(c_l4.shape[0]) > 0:
                    c_parts.append(c_l4)
                    pe_parts.append(pe_l4)
                    if return_positions:
                        pos_parts.append(
                            pos_l4
                            if (pos_l4 is not None and int(pos_l4.shape[0]) == int(c_l4.shape[0]))
                            else mx.arange(self.sink, self.sink + int(c_l4.shape[0]), dtype=mx.int32)
                        )
            else:
                q_abs = q_nope_abs_or_fn() if callable(q_nope_abs_or_fn) else q_nope_abs_or_fn
                lc, lpe, cold_mask_np = self.query_cold_with_mask(q_abs[0], q_pe[0])
                lpos = self._last_cold_pos
                mx.eval(lc, lpe)
                if int(lc.shape[0]) > 0:
                    c_parts.append(lc)
                    pe_parts.append(lpe)
                    if return_positions:
                        pos_parts.append(lpos)
                    if return_mask:
                        mask_parts.append(mx.array(cold_mask_np, dtype=mx.bool_))
                # NEVER warm _dec_c on L > 1 (mirror torch_mla.py) so the next L == 1
                # prompt[-1] step ALWAYS performs a fresh L4 lookup for its own query!
                self._clear_dec_state()
        elif L > 1:
            self._clear_dec_state()

        # 3. L1_hot chronological window
        n_hot = int(self.hot_pos.shape[0])
        if n_hot > 0:
            c_parts.append(self.hot_c)
            pe_parts.append(self.hot_pe)
            if return_positions:
                pos_parts.append(self.hot_pos)
            if return_mask and L > 1:
                mask_parts.append(mx.ones((L, n_hot), dtype=mx.bool_))

        # 4. Current incoming tokens (strict lower-triangular causal mask for L > 1)
        c_parts.append(c_cur.astype(self.dtype))
        pe_parts.append(pe_cur.astype(self.dtype))
        if return_positions:
            pos_parts.append(mx.arange(self.offset, self.offset + L, dtype=mx.int32))
        if return_mask and L > 1:
            q_i = mx.arange(L, dtype=mx.int32)[:, None]
            k_i = mx.arange(L, dtype=mx.int32)[None, :]
            mask_parts.append(q_i >= k_i)

        K_c = c_parts[0] if len(c_parts) == 1 else mx.concatenate(c_parts, axis=0)
        K_pe = pe_parts[0] if len(pe_parts) == 1 else mx.concatenate(pe_parts, axis=0)
        K_pos = (
            (pos_parts[0] if len(pos_parts) == 1 else mx.concatenate(pos_parts, axis=0))
            if return_positions
            else None
        )
        if not return_mask:
            return (K_c, K_pe, K_pos) if return_positions else (K_c, K_pe)
        full_mask = (
            None
            if L <= 1
            else (mask_parts[0] if len(mask_parts) == 1 else mx.concatenate(mask_parts, axis=1))[None, None, :, :]
        )
        return (K_c, K_pe, full_mask, K_pos) if return_positions else (K_c, K_pe, full_mask)

    def update_and_attend(
        self,
        q_nope_abs: mx.array,  # (B, H, L, d_c)
        q_pe: mx.array,        # (B, H, L, d_pe)
        c_kv: mx.array,        # (B, 1, L, d_c) or (B, L, d_c) or (L, d_c)
        k_pe: mx.array,        # (B, 1, L, d_pe) or (B, L, d_pe) or (L, d_pe)
        scale: float,
        *,
        query_l4: bool = True,
    ) -> mx.array:
        """Attend over strictly disjoint L0 U L4_paged U L1_hot U current with exact per-query causality, then update cache."""
        B, H, L, _ = q_nope_abs.shape
        if B != 1:
            raise NotImplementedError(
                f"HorizonMLACache currently supports batch_size == 1 only; received batch_size={B}"
            )

        if c_kv.ndim == 4:
            c_cur = c_kv[0, 0]
            pe_cur = k_pe[0, 0]
        elif c_kv.ndim == 3:
            c_cur = c_kv[0]
            pe_cur = k_pe[0]
        else:
            c_cur = c_kv
            pe_cur = k_pe

        K_c, K_pe, attn_mask = self.fetch_active_latents(
            q_nope_abs, q_pe, c_cur, pe_cur, query_l4=query_l4, return_mask=True
        )
        lat_res = (
            self.get_active_latent_residual(q_nope_abs, q_pe, scale=scale)
            if (self.value_residual and query_l4 and L == 1 and self._n_cold > 0)
            else None
        )
        out = mla_absorbed_attention(
            q_nope_abs,
            q_pe,
            K_c[None, None, :, :],
            K_pe[None, None, :, :],
            scale=scale,
            mask=attn_mask,
            latent_residual=lat_res,
        )

        # Update cache with incoming tokens
        self.update(c_cur, pe_cur)
        return out

    def truncate(self, n: int) -> None:
        """Roll cache back to exactly `n` tokens, restoring L1_hot from L0/L4 if needed."""
        n = max(0, min(int(n), self.offset))
        if n == self.offset:
            return
        self._clear_dec_state()

        if n == 0:
            self.offset = 0
            self.n_sink = 0
            self.hot_start = 0
            self._mu_c = None
            self._mu_pe = None
            self.sink_c = mx.zeros((self.sink, self.d_c), dtype=self.dtype)
            self.sink_pe = mx.zeros((self.sink, self.d_pe), dtype=self.dtype)
            self.hot_c = mx.zeros((0, self.d_c), dtype=self.dtype)
            self.hot_pe = mx.zeros((0, self.d_pe), dtype=self.dtype)
            self.hot_pos = mx.zeros((0,), dtype=mx.int32)
            self._truncate_cold(0)
            return

        if n >= self.hot_start:
            keep = n - self.hot_start
            self.hot_c = mx.contiguous(self.hot_c[:keep])
            self.hot_pe = mx.contiguous(self.hot_pe[:keep])
            self.hot_pos = mx.contiguous(self.hot_pos[:keep])
            self.n_sink = min(self.n_sink, n)
            self.offset = n
            return

        # Deep rollback into L4 (and possibly L0): reconstruct L1_hot cleanly
        raw_start = max(0, n - self.hot_window)
        if self.is_disk and raw_start > self.sink:
            B = self.box_block_size
            new_hot_start = self.sink + ((raw_start - self.sink) // B) * B
        else:
            new_hot_start = raw_start

        hot_c_parts: list[mx.array] = []
        hot_pe_parts: list[mx.array] = []
        # Portion from L0 sinks: [new_hot_start .. min(n, sink))
        if new_hot_start < self.sink:
            hi_sk = min(n, self.sink)
            hot_c_parts.append(self.sink_c[new_hot_start:hi_sk])
            hot_pe_parts.append(self.sink_pe[new_hot_start:hi_sk])
        # Portion from L4 cold store: [max(new_hot_start, sink) .. n)
        if n > self.sink:
            c_lo = max(new_hot_start, self.sink) - self.sink
            c_hi = n - self.sink
            if c_hi > c_lo:
                idx = np.arange(c_lo, c_hi, dtype=np.int32)
                rc, rpe = self._gather_cold_indices(idx)
                hot_c_parts.append(rc)
                hot_pe_parts.append(rpe)

        if hot_c_parts:
            self.hot_c = mx.contiguous(
                hot_c_parts[0] if len(hot_c_parts) == 1 else mx.concatenate(hot_c_parts, axis=0)
            )
            self.hot_pe = mx.contiguous(
                hot_pe_parts[0] if len(hot_pe_parts) == 1 else mx.concatenate(hot_pe_parts, axis=0)
            )
            self.hot_pos = mx.arange(new_hot_start, n, dtype=mx.int32)
        else:
            self.hot_c = mx.zeros((0, self.d_c), dtype=self.dtype)
            self.hot_pe = mx.zeros((0, self.d_pe), dtype=self.dtype)
            self.hot_pos = mx.zeros((0,), dtype=mx.int32)

        new_cold_len = max(0, new_hot_start - self.sink)
        self._truncate_cold(new_cold_len)
        self.hot_start = new_hot_start
        self.n_sink = min(self.n_sink, n)
        self.offset = n
        mx.eval(self.hot_c, self.hot_pe, self.hot_pos)

    def _truncate_cold(self, new_n: int) -> None:
        new_n = max(0, min(int(new_n), self._n_cold))
        if new_n == self._n_cold:
            return
        if not self.is_disk:
            self._n_cold = new_n
            return
        B = self.box_block_size
        new_nb = new_n // B
        new_rem = new_n % B
        if new_nb < self._n_blocks and new_rem > 0:
            blk = self._read_blocks_disk(np.array([new_nb], dtype=np.int32))[0]
            if self._wht_bits > 0:
                self._tail_c_wht[:new_rem] = blk["c_wht"][:new_rem]
                self._tail_pe_wht[:new_rem] = blk["pe_wht"][:new_rem]
            else:
                self._tail_c[:new_rem] = blk["c"][:new_rem]
                self._tail_pe[:new_rem] = blk["pe"][:new_rem]
                self._tail_cs[:new_rem] = blk["cs"][:new_rem]
                self._tail_ps[:new_rem] = blk["ps"][:new_rem]
            self._tail_pos[:new_rem] = blk["pos"][:new_rem]
        old_nb = self._n_blocks
        self._n_blocks = new_nb
        self._tail_n = new_rem
        self._n_cold = new_n
        if self._base_readonly:
            if new_nb < self._base_n_blocks:
                # Logically retract base blocks without ever mutating persisted O_RDONLY files!
                self._base_n_blocks = new_nb
                if self._delta_layer_cipher is not None:
                    self._delta_layer_cipher.bump_epoch("blk", from_idx=0)
                    self._delta_layer_cipher.bump_epoch("box", from_idx=0)
                if self._delta_blk_fd >= 0 and self._delta_box_fd >= 0:
                    try:
                        os.ftruncate(self._delta_blk_fd, 0)
                        os.ftruncate(self._delta_box_fd, 0)
                    except Exception:
                        pass
            elif new_nb < old_nb:
                rel_nb = new_nb - self._base_n_blocks
                if self._delta_layer_cipher is not None:
                    self._delta_layer_cipher.bump_epoch("blk", from_idx=rel_nb)
                    self._delta_layer_cipher.bump_epoch("box", from_idx=rel_nb)
                if self._delta_blk_fd >= 0 and self._delta_box_fd >= 0:
                    try:
                        os.ftruncate(self._delta_blk_fd, rel_nb * self._disk_blk_bytes)
                        os.ftruncate(self._delta_box_fd, rel_nb * self._disk_box_bytes)
                    except Exception:
                        pass
        else:
            if self._layer_cipher is not None and new_nb < old_nb:
                self._layer_cipher.bump_epoch("blk", from_idx=new_nb)
                self._layer_cipher.bump_epoch("box", from_idx=new_nb)
            if self._owns_fds and self._blk_fd >= 0 and self._box_fd >= 0:
                try:
                    os.ftruncate(self._blk_fd, self._n_blocks * self._disk_blk_bytes)
                    os.ftruncate(self._box_fd, self._n_blocks * self._disk_box_bytes)
                except Exception:
                    pass


def _extract_kv_b_weights(
    kv_b_proj: nn.Module,
    num_heads: int,
    qk_nope_head_dim: int,
    v_head_dim: int,
    kv_lora_rank: int,
) -> tuple[mx.array, mx.array]:
    """Extract (W_UK, W_UV) from a DeepSeek-V2 style `kv_b_proj` Linear or QuantizedLinear."""
    if hasattr(kv_b_proj, "bits") and hasattr(kv_b_proj, "scales"):
        w = mx.dequantize(
            kv_b_proj.weight,
            kv_b_proj.scales,
            getattr(kv_b_proj, "biases", None),
            group_size=kv_b_proj.group_size,
            bits=kv_b_proj.bits,
            mode=getattr(kv_b_proj, "mode", "affine"),
        )
    else:
        w = kv_b_proj.weight
    w3 = w.reshape(num_heads, qk_nope_head_dim + v_head_dim, kv_lora_rank)
    w_uk = w3[:, :qk_nope_head_dim, :]      # (H, d_nope, d_c)
    w_uv = w3[:, qk_nope_head_dim:, :]      # (H, d_v, d_c)
    return w_uk, w_uv


class HorizonMLAAttention(nn.Module):
    """Zero-weight-copy HorizonKV wrapper around DeepSeek-V2 / V3 / Kimi-K2 MLA attention."""

    def __init__(self, orig_attn: nn.Module):
        super().__init__()
        self._orig = orig_attn

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if not isinstance(cache, HorizonMLACache):
            return self._orig(x, mask=mask, cache=cache)

        attn = self._orig
        B, L, _ = x.shape
        if B != 1:
            raise NotImplementedError(
                f"HorizonMLAAttention currently supports batch_size == 1 only; received batch_size={B}"
            )

        num_heads = int(getattr(attn, "num_heads", None) or getattr(attn, "n_heads"))
        q_head_dim = int(attn.q_head_dim)
        qk_nope_head_dim = int(attn.qk_nope_head_dim)
        qk_rope_head_dim = int(attn.qk_rope_head_dim)
        kv_lora_rank = int(attn.kv_lora_rank)
        v_head_dim = int(attn.v_head_dim)

        # 1. Query projections
        if getattr(attn, "q_lora_rank", None) is None:
            q = attn.q_proj(x)
        else:
            q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(x)))
        q = q.reshape(B, L, num_heads, q_head_dim).transpose(0, 2, 1, 3)
        q_nope, q_pe = mx.split(q, [qk_nope_head_dim], axis=-1)

        # 2. Compressed latent c_KV + shared rotary key k_pe
        compressed_kv = attn.kv_a_proj_with_mqa(x)
        compressed_kv, k_pe = mx.split(compressed_kv, [kv_lora_rank], axis=-1)
        c_kv = attn.kv_a_layernorm(compressed_kv)
        k_pe = k_pe.reshape(B, L, 1, qk_rope_head_dim).transpose(0, 2, 1, 3)

        offset = cache.offset
        q_pe = attn.rope(q_pe, offset=offset)
        k_pe = attn.rope(k_pe, offset=offset)

        # 3. Fetch compact active latents (L0 U L4_paged U L1_hot U current) and attend!
        # Always query L4 once cold history exists (including L > 512 via bounded tiling)
        # while enforcing exact per-query causal masks!
        c_cur = c_kv[0]      # (L, kv_lora_rank)
        pe_cur = k_pe[0, 0]  # (L, qk_rope_head_dim)
        act_dtype = x.dtype
        use_l4 = (L == 1) or (cache._n_cold > 0)
        is_v3_path = hasattr(attn, "embed_q") and hasattr(attn, "unembed_out")

        has_custom_mask = isinstance(mask, mx.array)
        if mask is not None and not has_custom_mask and mask != "causal":
            raise ValueError(f"HorizonMLAAttention received unsupported mask: {mask!r}")
        total_k_all = offset + L

        def _attend_slice(
            qn_s: mx.array,
            qp_s: mx.array,
            cc_s: mx.array,
            cp_s: mx.array,
            q_l4: bool,
            q_start: int,
        ) -> mx.array:
            Ls = int(cc_s.shape[0])
            if is_v3_path:
                q_abs_box: list[mx.array] = []

                def _get_q_abs_v3() -> mx.array:
                    if not q_abs_box:
                        q_abs_box.append(attn.embed_q(qn_s))
                    return q_abs_box[0]

                if has_custom_mask:
                    K_c, K_pe, attn_mask, K_pos = cache.fetch_active_latents(
                        _get_q_abs_v3, qp_s, cc_s, cp_s, query_l4=q_l4, return_mask=True, return_positions=True
                    )
                    eff_mask, any_valid = _combine_caller_mask_mlx(
                        mask, attn_mask, K_pos, q_start=q_start, q_len=Ls, total_k=total_k_all, q_total=L
                    )
                else:
                    K_c, K_pe, eff_mask = cache.fetch_active_latents(
                        _get_q_abs_v3, qp_s, cc_s, cp_s, query_l4=q_l4, return_mask=True
                    )
                    any_valid = None
                if Ls == 1:
                    q_abs = _get_q_abs_v3()
                    lat_res = (
                        cache.get_active_latent_residual(q_abs, qp_s, scale=float(attn.scale))
                        if (cache.value_residual and q_l4 and not has_custom_mask and cache._n_cold > 0)
                        else None
                    )
                    out_latent = mla_absorbed_attention(
                        q_abs,
                        qp_s,
                        K_c[None, None, :, :],
                        K_pe[None, None, :, :],
                        scale=float(attn.scale),
                        mask=eff_mask,
                        latent_residual=lat_res,
                    )
                    if any_valid is not None:
                        out_latent = mx.where(any_valid, out_latent, mx.zeros_like(out_latent))
                    out_s = attn.unembed_out(out_latent.astype(act_dtype))
                else:
                    kc_4 = K_c.astype(act_dtype)[None, None, :, :]
                    k_nope = attn.embed_q(kc_4, transpose=False)
                    values = attn.unembed_out(kc_4)
                    k_pe_exp = mx.repeat(K_pe.astype(act_dtype)[None, None, :, :], num_heads, axis=1)
                    keys = mx.concatenate([k_nope, k_pe_exp], axis=-1)
                    queries = mx.concatenate([qn_s, qp_s], axis=-1)
                    out_s = mx.fast.scaled_dot_product_attention(
                        queries, keys, values, scale=float(attn.scale), mask=eff_mask
                    )
                    if any_valid is not None:
                        out_s = mx.where(any_valid, out_s, mx.zeros_like(out_s))
            else:
                kv_b_cache: list[tuple[mx.array, mx.array]] = []
                q_abs_v2_box: list[mx.array] = []

                def _get_uk_uv_v2() -> tuple[mx.array, mx.array]:
                    if not kv_b_cache:
                        kv_b_cache.append(
                            _extract_kv_b_weights(
                                attn.kv_b_proj, num_heads, qk_nope_head_dim, v_head_dim, kv_lora_rank
                            )
                        )
                    return kv_b_cache[0]

                def _get_q_abs_v2() -> mx.array:
                    if not q_abs_v2_box:
                        w_uk, _ = _get_uk_uv_v2()
                        q_abs_v2_box.append(mx.matmul(qn_s.astype(w_uk.dtype), w_uk))
                    return q_abs_v2_box[0]

                if has_custom_mask:
                    K_c, K_pe, attn_mask, K_pos = cache.fetch_active_latents(
                        _get_q_abs_v2, qp_s, cc_s, cp_s, query_l4=q_l4, return_mask=True, return_positions=True
                    )
                    eff_mask, any_valid = _combine_caller_mask_mlx(
                        mask, attn_mask, K_pos, q_start=q_start, q_len=Ls, total_k=total_k_all, q_total=L
                    )
                else:
                    K_c, K_pe, eff_mask = cache.fetch_active_latents(
                        _get_q_abs_v2, qp_s, cc_s, cp_s, query_l4=q_l4, return_mask=True
                    )
                    any_valid = None

                if (
                    Ls == 1
                    and cache.value_residual
                    and q_l4
                    and not has_custom_mask
                    and cache._n_cold > 0
                    and getattr(attn.kv_b_proj, "bias", None) is None
                ):
                    q_abs = _get_q_abs_v2()
                    _, w_uv = _get_uk_uv_v2()
                    lat_res = cache.get_active_latent_residual(q_abs, qp_s, scale=float(attn.scale))
                    out_latent = mla_absorbed_attention(
                        q_abs,
                        qp_s,
                        K_c[None, None, :, :],
                        K_pe[None, None, :, :],
                        scale=float(attn.scale),
                        mask=eff_mask,
                        latent_residual=lat_res,
                    )
                    out_s = mx.matmul(out_latent.astype(w_uv.dtype), w_uv.swapaxes(-1, -2)).astype(act_dtype)
                else:
                    P = int(K_c.shape[0])
                    kv_exp = attn.kv_b_proj(K_c.astype(act_dtype))
                    kv_exp = kv_exp.reshape(1, P, num_heads, qk_nope_head_dim + v_head_dim).transpose(0, 2, 1, 3)
                    k_nope, values = mx.split(kv_exp, [qk_nope_head_dim], axis=-1)
                    k_pe_exp = mx.repeat(K_pe.astype(act_dtype)[None, None, :, :], num_heads, axis=1)
                    keys = mx.concatenate([k_nope, k_pe_exp], axis=-1)
                    queries = mx.concatenate([qn_s, qp_s], axis=-1)
                    out_s = mx.fast.scaled_dot_product_attention(
                        queries, keys, values, scale=float(attn.scale), mask=eff_mask
                    )
                    if any_valid is not None:
                        out_s = mx.where(any_valid, out_s, mx.zeros_like(out_s))
            cache.update(cc_s, cp_s)
            return out_s

        # Sub-chunk any L4-active follow-up prompt (L > 32, including L > 512!) so union KV stays bounded O(1)!
        if use_l4 and L > 32 and cache._n_cold > 0:
            out_parts = []
            for s0 in range(0, L, 32):
                s1 = min(s0 + 32, L)
                out_parts.append(
                    _attend_slice(q_nope[:, :, s0:s1, :], q_pe[:, :, s0:s1, :], c_cur[s0:s1], pe_cur[s0:s1], True, s0)
                )
            out = mx.concatenate(out_parts, axis=2)
        else:
            out = _attend_slice(q_nope, q_pe, c_cur, pe_cur, use_l4, 0)

        out = out.transpose(0, 2, 1, 3).reshape(B, L, -1).astype(act_dtype)
        return attn.o_proj(out)


def _get_layers(model: nn.Module) -> list[nn.Module]:
    layers = getattr(model, "layers", None)
    if layers is not None:
        return list(layers)
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "layers", None) is not None:
        return list(inner.layers)
    return []


def is_mla_attention(attn: Any) -> bool:
    if isinstance(attn, HorizonMLAAttention):
        return True
    return hasattr(attn, "kv_a_proj_with_mqa") or hasattr(attn, "kv_lora_rank")


def patch_mla_with_horizonkv(model: nn.Module) -> int:
    """Wrap all MLA attention layers of a loaded DeepSeek-V2/V3/Kimi-K2 model with HorizonMLAAttention."""
    patched = 0
    for layer in _get_layers(model):
        attn = getattr(layer, "self_attn", None)
        if attn is not None and is_mla_attention(attn):
            if not isinstance(attn, HorizonMLAAttention):
                layer.self_attn = HorizonMLAAttention(attn)
            patched += 1
    return patched


def make_mla_horizonkv_cache(
    model: nn.Module,
    *,
    disk_dir: Optional[Path] = None,
    sink: int = 16,
    hot_window: int = 512,
    refresh_interval: int = 16,
    box_block_size: int = 16,
    box_top_blocks: int = 96,
    top_tokens: int = 384,
    k_per_query: int = 32,
    dtype: mx.Dtype = mx.bfloat16,
    encrypt_l4: bool = False,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    value_residual: bool = False,
    cold_quant: str = "int8",
) -> list[HorizonMLACache]:
    """Create a per-layer list of `HorizonMLACache` objects for an MLA model."""
    caches: list[HorizonMLACache] = []
    base_dir = Path(disk_dir) if disk_dir is not None else None
    sc: Optional[Any] = None
    if encrypt_l4 or encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        sc = L4SessionCipher(master_key=encryption_key)
    try:
        for li, layer in enumerate(_get_layers(model)):
            attn = getattr(layer, "self_attn", None)
            orig = attn._orig if isinstance(attn, HorizonMLAAttention) else attn
            d_c = int(getattr(orig, "kv_lora_rank", 512))
            d_pe = int(getattr(orig, "qk_rope_head_dim", 64))
            dp = (base_dir / f"L{li:02d}") if base_dir is not None else None
            caches.append(
                HorizonMLACache(
                    kv_lora_rank=d_c,
                    qk_rope_head_dim=d_pe,
                    sink=sink,
                    hot_window=hot_window,
                    disk_path=dp,
                    box_block_size=box_block_size,
                    box_top_blocks=box_top_blocks,
                    top_tokens=top_tokens,
                    k_per_query=k_per_query,
                    refresh_interval=refresh_interval,
                    dtype=dtype,
                    value_residual=bool(value_residual),
                    cold_quant=cold_quant,
                    _session_cipher=sc,
                    _layer_cipher=sc.for_layer(li) if sc is not None else None,
                )
            )
    except Exception:
        for c in caches:
            c.close()
        raise
    finally:
        if sc is not None:
            sc.release()
    return caches


def prefill_mla_layerwise_l4(
    model: nn.Module,
    input_ids: mx.array,
    caches: list[HorizonMLACache],
    *,
    q_chunk: int = 1024,
) -> mx.array:
    """Zero-drift Layer-by-Layer Flash Prefill for MLA models -> O(1) GPU KV + O(1) Host RAM NVMe L4.

    Computes exact causal attention one layer at a time so only ONE layer's compressed latent
    stream `(c_KV, k_pe)` is ever transiently live in GPU memory (~1/L of stock KV!), writes
    cold blocks straight to `F_NOCACHE` NVMe Direct-I/O, and immediately frees the layer buffer
    before advancing to layer `l + 1`. Eliminates multi-layer sliding-window prefill drift.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"Expected 2D input_ids of shape (1, T), got shape {tuple(input_ids.shape)}")
    if int(input_ids.shape[0]) != 1:
        raise NotImplementedError(
            f"prefill_mla_layerwise_l4 currently supports batch_size == 1 only; received batch_size={int(input_ids.shape[0])}"
        )
    layers = _get_layers(model)
    if len(caches) != len(layers):
        raise ValueError(f"Expected {len(layers)} caches for {len(layers)} layers, got {len(caches)}")
    if any(c.offset != 0 for c in caches):
        raise ValueError(
            "prefill_mla_layerwise_l4 requires fresh empty caches (all c.offset == 0); "
            "received non-empty cache."
        )
    T = int(input_ids.shape[1])
    inner = getattr(model, "model", model)
    h = inner.embed_tokens(input_ids)
    mx.eval(h)

    for li, layer in enumerate(layers):
        raw_attn = layer.self_attn
        attn = raw_attn._orig if isinstance(raw_attn, HorizonMLAAttention) else raw_attn
        c = caches[li]
        num_heads = int(getattr(attn, "num_heads", None) or getattr(attn, "n_heads"))
        q_head_dim = int(attn.q_head_dim)
        qk_nope = int(attn.qk_nope_head_dim)
        qk_rope = int(attn.qk_rope_head_dim)
        kv_rank = int(attn.kv_lora_rank)
        act_dtype = h.dtype

        xn = layer.input_layernorm(h)
        mx.eval(xn)

        # 1. Project & spill this layer's compressed (c_KV, k_pe) in chunks into HorizonMLACache
        ckv_list: list[mx.array] = []
        kpe_list: list[mx.array] = []
        for s0 in range(0, T, q_chunk):
            s1 = min(s0 + q_chunk, T)
            raw = attn.kv_a_proj_with_mqa(xn[:, s0:s1])
            cc, kp = mx.split(raw, [kv_rank], axis=-1)
            cc = attn.kv_a_layernorm(cc)
            kp = attn.rope(kp.reshape(1, s1 - s0, 1, qk_rope).transpose(0, 2, 1, 3), offset=s0)
            mx.eval(cc, kp)
            ckv_list.append(cc)
            kpe_list.append(kp)
            c.update(cc[0], kp[0, 0])

        c_all = ckv_list[0] if len(ckv_list) == 1 else mx.concatenate(ckv_list, axis=1)    # (1, T, d_c)
        pe_all = kpe_list[0] if len(kpe_list) == 1 else mx.concatenate(kpe_list, axis=2)   # (1, 1, T, d_pe)
        del ckv_list, kpe_list

        # 2. Exact causal Flash-SDPA for this single layer (chunked over Q, keeping transient VRAM bounded!)
        if hasattr(attn, "embed_q") and hasattr(attn, "unembed_out"):
            k_nope = attn.embed_q(c_all[:, None, :, :], transpose=False)
            vals = attn.unembed_out(c_all[:, None, :, :])
        else:
            # Expand kv_b_proj in chunks so peak transient stays bounded even at 64K-128K
            kn_p: list[mx.array] = []
            vl_p: list[mx.array] = []
            for s0 in range(0, T, 4096):
                s1 = min(s0 + 4096, T)
                kv_e = attn.kv_b_proj(c_all[0, s0:s1]).reshape(1, s1 - s0, num_heads, -1).transpose(0, 2, 1, 3)
                kn_s, vl_s = mx.split(kv_e, [qk_nope], axis=-1)
                mx.eval(kn_s, vl_s)
                kn_p.append(kn_s)
                vl_p.append(vl_s)
            k_nope = kn_p[0] if len(kn_p) == 1 else mx.concatenate(kn_p, axis=2)
            vals = vl_p[0] if len(vl_p) == 1 else mx.concatenate(vl_p, axis=2)
            del kn_p, vl_p

        keys = mx.concatenate([k_nope, mx.repeat(pe_all, num_heads, axis=1)], axis=-1)
        mx.eval(keys, vals)
        del c_all, pe_all, k_nope

        out_chunks: list[mx.array] = []
        for s0 in range(0, T, q_chunk):
            s1 = min(s0 + q_chunk, T)
            x_sl = xn[:, s0:s1]
            if getattr(attn, "q_lora_rank", None) is None:
                q = attn.q_proj(x_sl)
            else:
                q = attn.q_b_proj(attn.q_a_layernorm(attn.q_a_proj(x_sl)))
            q = q.reshape(1, s1 - s0, num_heads, q_head_dim).transpose(0, 2, 1, 3)
            qn, qp = mx.split(q, [qk_nope], axis=-1)
            qp = attn.rope(qp, offset=s0)
            qs = mx.concatenate([qn, qp], axis=-1)
            o_c = mx.fast.scaled_dot_product_attention(
                qs, keys[:, :, :s1, :], vals[:, :, :s1, :], scale=float(attn.scale), mask="causal"
            )
            o_c = attn.o_proj(o_c.transpose(0, 2, 1, 3).reshape(1, s1 - s0, -1).astype(act_dtype))
            h_res = h[:, s0:s1] + o_c
            h_out = h_res + layer.mlp(layer.post_attention_layernorm(h_res))
            mx.eval(h_out)
            out_chunks.append(h_out)

        h = out_chunks[0] if len(out_chunks) == 1 else mx.concatenate(out_chunks, axis=1)
        del keys, vals, xn, out_chunks
        mx.clear_cache()

    h_last = inner.norm(h[:, -1:, :])
    logits = model.lm_head(h_last) if hasattr(model, "lm_head") else inner.embed_tokens.as_linear(h_last)
    mx.eval(logits)
    return logits


def _build_mla_config_fingerprint(
    layers_meta: list[dict[str, Any]],
    model_fingerprint: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    """Build deterministic structural config + optional model fingerprint for safe session resume."""
    mla_layers = [lm for lm in layers_meta if lm.get("type") == "hkv_mla"]
    struct = {
        "n_layers": len(layers_meta),
        "n_mla_layers": len(mla_layers),
        "layer_shapes": [
            {
                "layer_idx": int(lm["layer_idx"]),
                "d_c": int(lm["d_c"]),
                "d_pe": int(lm["d_pe"]),
                "sink": int(lm["sink"]),
                "hot_window": int(lm["hot_window"]),
                "box_block_size": int(lm["box_block_size"]),
                "dtype": str(lm.get("dtype", "bfloat16")),
            }
            for lm in mla_layers
        ],
    }
    if model_fingerprint is not None:
        struct["model"] = model_fingerprint
    canon = json.dumps(struct, sort_keys=True, separators=(",", ":")).encode("utf-8")
    struct["sha256"] = hashlib.sha256(canon).hexdigest()
    return struct


def _canonical_mla_manifest_bytes(payload: dict[str, Any]) -> bytes:
    clean = dict(payload)
    enc = clean.get("encryption")
    if isinstance(enc, dict):
        enc_c = dict(enc)
        enc_c.pop("manifest_mac_hex", None)
        clean["encryption"] = enc_c
    return json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _resolve_session_relpath(sdir: Path, rel_path: str) -> Path:
    """Resolve `rel_path` strictly inside `sdir` (blocks path traversal & external symlinks)."""
    if not isinstance(rel_path, str) or not rel_path:
        raise ValueError(f"Invalid empty session relative path: {rel_path!r}")
    p_rel = Path(rel_path)
    if p_rel.is_absolute():
        raise ValueError(f"Refusing absolute path in session manifest: {rel_path!r}")
    root = sdir.resolve()
    target = (root / p_rel).resolve()
    try:
        target.relative_to(root)
    except ValueError as exc:
        raise ValueError(f"Session manifest path escapes session directory: {rel_path!r}") from exc
    return target


def _write_reencrypted_mla_files(
    c: HorizonMLACache,
    dst_blk: Path,
    dst_box: Path,
    dst_lc: Optional[Any],
) -> tuple[int, int]:
    """Stream `.mla.blk` + `.mla.box` across base+delta atomically into `dst_blk`/`dst_box`."""
    dst_blk.parent.mkdir(parents=True, exist_ok=True)
    dst_blk_sz = dst_lc.disk_record_bytes(c._blk_bytes) if dst_lc is not None else c._blk_bytes
    dst_box_sz = dst_lc.disk_record_bytes(c._box_bytes) if dst_lc is not None else c._box_bytes
    tmp_blk = dst_blk.with_name(f".{dst_blk.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    tmp_box = dst_box.with_name(f".{dst_box.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    out_blk = os.open(str(tmp_blk), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    out_box = os.open(str(tmp_box), os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
    _enable_nocache(out_blk)
    _enable_nocache(out_box)
    try:
        sub = 2048
        for b0 in range(0, c._n_blocks, sub):
            b1 = min(b0 + sub, c._n_blocks)
            cnt = b1 - b0
            raw_blk = c._pread_blk_range_plain(b0, cnt)
            raw_box, _ = c._pread_box_range_plain(b0, cnt)
            if dst_lc is not None:
                enc_blk = dst_lc.encrypt_records("blk", b0, raw_blk, c._blk_bytes)
                enc_box = dst_lc.encrypt_records("box", b0, raw_box, c._box_bytes)
            else:
                enc_blk, enc_box = raw_blk, raw_box
            _pwrite_all(out_blk, enc_blk, b0 * dst_blk_sz)
            _pwrite_all(out_box, enc_box, b0 * dst_box_sz)
        _fsync_fd(out_blk)
        _fsync_fd(out_box)
        _drop_page_cache(out_blk, 0, 0)
        _drop_page_cache(out_box, 0, 0)
        os.close(out_blk)
        os.close(out_box)
        out_blk = -1
        out_box = -1
        os.replace(tmp_blk, dst_blk)
        os.replace(tmp_box, dst_box)
        _fsync_dir(dst_blk.parent)
        return int(c._n_blocks * dst_blk_sz), int(c._n_blocks * dst_box_sz)
    except Exception:
        if out_blk >= 0:
            os.close(out_blk)
        if out_box >= 0:
            os.close(out_box)
        tmp_blk.unlink(missing_ok=True)
        tmp_box.unlink(missing_ok=True)
        raise


def save_mla_session(
    caches: list[HorizonMLACache],
    session_dir: Path,
    *,
    model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> Path:
    """Persist self-contained MLA NVMe L4 block/box files + lossless GPU L0/L1_hot + decode working set.

    Replacement saves into an existing session directory stage into an isolated immutable
    `gen_<id>/` subdirectory before atomically replacing `meta.json`, so an interrupted overwrite
    never mixes generations. All export reads use the caller's open file descriptors (never
    reopening by path), and any in-place live writer is frozen read-only so subsequent rollback
    cannot truncate persisted files.
    """
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    meta_path = sdir / "meta.json"

    mla_caches = [c for c in caches if isinstance(c, HorizonMLACache)]
    if mla_caches:
        offsets = {int(c.offset) for c in mla_caches}
        if len(offsets) > 1:
            raise ValueError(
                f"Refusing to save inconsistent MLA session: layer offsets disagree ({sorted(offsets)})."
            )

    # Whenever replacing an existing saved session, isolate the entire new generation in a fresh
    # subdirectory so any failure leaves the prior generation 100% untouched!
    replacing = meta_path.exists()
    prev_root_files: list[str] = []
    if replacing:
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(prev_meta, dict):
                sf = prev_meta.get("state_file")
                if isinstance(sf, str) and sf and not sf.startswith("gen_"):
                    prev_root_files.append(sf)
                for plm in prev_meta.get("layers", []):
                    if isinstance(plm, dict):
                        rp = plm.get("disk_relpath")
                        if isinstance(rp, str) and rp and not rp.startswith("gen_"):
                            prev_root_files.extend([f"{rp}.mla.blk", f"{rp}.mla.box"])
        except Exception:
            prev_root_files = []
    gen_prefix: Optional[str] = f"gen_{uuid.uuid4().hex[:8]}" if replacing else None
    gen_root = (sdir / gen_prefix) if gen_prefix is not None else sdir
    nvme_dir = gen_root / "nvme"
    nvme_dir.mkdir(parents=True, exist_ok=True)

    any_enc = any(c.encrypt_l4 for c in mla_caches)
    save_cipher: Optional[Any] = None
    owns_save_cipher = False
    if encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        save_cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)
        owns_save_cipher = True
    elif any_enc:
        first_sc = next((c._session_cipher for c in mla_caches if c._session_cipher is not None), None)
        if first_sc is None:
            raise RuntimeError("Encrypted MLA cache has already been closed / crypto-shredded.")
        save_cipher = first_sc.spawn_resalted()
        owns_save_cipher = True

    committed = False
    try:
        arrays: dict[str, np.ndarray] = {}
        layers_meta: list[dict[str, Any]] = []
        freeze_after_commit: list[HorizonMLACache] = []

        for li, c in enumerate(caches):
            if not isinstance(c, HorizonMLACache):
                layers_meta.append({"type": "other", "layer_idx": li})
                continue
            if not c.is_disk:
                raise ValueError("save_mla_session requires disk-backed HorizonMLACache (disk_dir != None)")

            if not c._base_readonly:
                _fsync_fd(c._blk_fd)
                _fsync_fd(c._box_fd)
            if c._delta_blk_fd >= 0:
                _fsync_fd(c._delta_blk_fd)
            if c._delta_box_fd >= 0:
                _fsync_fd(c._delta_box_fd)
            rel_stem = f"{gen_prefix}/nvme/L{li:02d}" if gen_prefix is not None else f"nvme/L{li:02d}"
            dst_blk = sdir / f"{rel_stem}.mla.blk"
            dst_box = sdir / f"{rel_stem}.mla.box"
            # Always stream from pinned open FDs (NEVER reopen c._blk_file by path!) so concurrent
            # directory replacement cannot splice another session's cold blocks into this export!
            if save_cipher is not None:
                dst_lc = save_cipher.for_layer(li)
                blk_nbytes, box_nbytes = _write_reencrypted_mla_files(c, dst_blk, dst_box, dst_lc)
                crypto_state: Optional[dict[str, Any]] = dst_lc.export_state()
            else:
                blk_nbytes, box_nbytes = _write_reencrypted_mla_files(c, dst_blk, dst_box, None)
                crypto_state = None
            # Guard against in-place save data loss & live rollback: freeze writer to O_RDONLY base!
            try:
                if (
                    (c._blk_file is not None and c._blk_file.resolve() == dst_blk.resolve())
                    or (c._box_file is not None and c._box_file.resolve() == dst_box.resolve())
                ):
                    c._unlink_on_close = False
                    freeze_after_commit.append(c)
            except Exception:
                pass

            sink_c_np, enc_sc = _mx_to_lossless_np(c.sink_c)
            sink_pe_np, _ = _mx_to_lossless_np(c.sink_pe)
            hot_c_np, _ = _mx_to_lossless_np(c.hot_c)
            hot_pe_np, _ = _mx_to_lossless_np(c.hot_pe)

            has_dec = bool(c._dec_c is not None and c._dec_pe is not None)
            lm: dict[str, Any] = {
                "type": "hkv_mla",
                "layer_idx": li,
                "d_c": int(c.d_c),
                "d_pe": int(c.d_pe),
                "sink": int(c.sink),
                "hot_window": int(c.hot_window),
                "box_block_size": int(c.box_block_size),
                "box_top_blocks": int(c.box_top_blocks),
                "top_tokens": int(c.top_tokens),
                "k_per_query": int(c.k_per_query),
                "expand_lo": int(c.expand_lo),
                "expand_hi": int(c.expand_hi),
                "max_l4_tokens": int(c.max_l4_tokens),
                "refresh_interval": int(c.refresh_interval),
                "dtype": _dtype_to_str(c.dtype),
                "tensor_encoding": enc_sc,
                "offset": int(c.offset),
                "n_sink": int(c.n_sink),
                "hot_start": int(c.hot_start),
                "n_cold": int(c._n_cold),
                "n_blocks": int(c._n_blocks),
                "tail_n": int(c._tail_n),
                "has_dec": has_dec,
                "dec_age": int(c._dec_age),
                "disk_relpath": rel_stem,
                "blk_bytes": blk_nbytes,
                "box_bytes": box_nbytes,
                "cold_quant": c.cold_quant,
                "value_residual": bool(c.value_residual),
                "has_wht_mu": bool(c._mu_c is not None and c._mu_pe is not None),
            }
            if crypto_state is not None:
                lm["crypto_state"] = crypto_state
            arrays[f"L{li:02d}_sink_c"] = sink_c_np
            arrays[f"L{li:02d}_sink_pe"] = sink_pe_np
            arrays[f"L{li:02d}_hot_c"] = hot_c_np
            arrays[f"L{li:02d}_hot_pe"] = hot_pe_np
            arrays[f"L{li:02d}_hot_pos"] = np.array(c.hot_pos, dtype=np.int32)
            if c._mu_c is not None and c._mu_pe is not None:
                arrays[f"L{li:02d}_mu_c"] = c._mu_c.astype(np.float32).copy()
                arrays[f"L{li:02d}_mu_pe"] = c._mu_pe.astype(np.float32).copy()
            if has_dec:
                dec_c_np, _ = _mx_to_lossless_np(c._dec_c)
                dec_pe_np, _ = _mx_to_lossless_np(c._dec_pe)
                arrays[f"L{li:02d}_dec_c"] = dec_c_np
                arrays[f"L{li:02d}_dec_pe"] = dec_pe_np
            if c._tail_n > 0:
                tn = c._tail_n
                if c._wht_bits > 0:
                    arrays[f"L{li:02d}_tail_c_wht"] = c._tail_c_wht[:tn].copy()
                    arrays[f"L{li:02d}_tail_pe_wht"] = c._tail_pe_wht[:tn].copy()
                else:
                    arrays[f"L{li:02d}_tail_c"] = c._tail_c[:tn].copy()
                    arrays[f"L{li:02d}_tail_pe"] = c._tail_pe[:tn].copy()
                    arrays[f"L{li:02d}_tail_cs"] = c._tail_cs[:tn].copy()
                    arrays[f"L{li:02d}_tail_ps"] = c._tail_ps[:tn].copy()
                arrays[f"L{li:02d}_tail_pos"] = c._tail_pos[:tn].copy()
            layers_meta.append(lm)

        state_save_id: Optional[str] = None
        state_sha256: Optional[str] = None
        if save_cipher is not None:
            state_name = "state.npz.enc"
            state_file = f"{gen_prefix}/{state_name}" if gen_prefix is not None else state_name
            buf = io.BytesIO()
            np.savez(buf, **arrays)
            state_save_id = os.urandom(16).hex()
            enc_state = save_cipher.encrypt_blob(
                "state_npz", buf.getvalue(), context=state_save_id.encode("ascii")
            )
            state_sha256 = hashlib.sha256(enc_state).hexdigest()
            state_path = sdir / state_file
            tmp_state = state_path.with_name(f".{state_name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
            try:
                fd_s = os.open(str(tmp_state), os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600)
                try:
                    mv_s = memoryview(enc_state)
                    w_s = 0
                    while w_s < len(mv_s):
                        nw = os.write(fd_s, mv_s[w_s:])
                        if nw <= 0:
                            raise OSError(f"Short write to {tmp_state}")
                        w_s += nw
                    os.fsync(fd_s)
                finally:
                    os.close(fd_s)
                os.replace(tmp_state, state_path)
                _fsync_dir(state_path.parent)
            except Exception:
                tmp_state.unlink(missing_ok=True)
                raise
        else:
            state_name = "state.npz"
            state_file = f"{gen_prefix}/{state_name}" if gen_prefix is not None else state_name
            state_path = sdir / state_file
            tmp_state = state_path.with_name(f".state.npz.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
            try:
                with open(tmp_state, "wb") as f_npz:
                    np.savez(f_npz, **arrays)
                    f_npz.flush()
                    os.fsync(f_npz.fileno())
                os.replace(tmp_state, state_path)
                _fsync_dir(state_path.parent)
            except Exception:
                try:
                    tmp_state.unlink(missing_ok=True)
                except Exception:
                    pass
                raise

        norm_model_fp: Optional[dict[str, Any]] = None
        if model_fingerprint is not None:
            from horizonkv.handoff import normalize_model_fingerprint

            norm_model_fp = normalize_model_fingerprint(model_fingerprint)
        fingerprint = _build_mla_config_fingerprint(layers_meta, model_fingerprint=norm_model_fp)
        meta_payload: dict[str, Any] = {
            "version": 2,
            "family": "mla",
            "self_contained": True,
            "state_file": state_file,
            "config_fingerprint": fingerprint,
            "layers": layers_meta,
        }
        if norm_model_fp is not None:
            meta_payload["model_fingerprint"] = norm_model_fp
            meta_payload["model_hash"] = norm_model_fp["sha256"]
        if state_save_id is not None:
            meta_payload["state_save_id"] = state_save_id
        if state_sha256 is not None:
            meta_payload["state_sha256"] = state_sha256
        if save_cipher is not None:
            enc_meta = save_cipher.make_metadata()
            meta_payload["encryption"] = enc_meta
            enc_meta["manifest_mac_hex"] = save_cipher.sign_manifest(
                _canonical_mla_manifest_bytes(meta_payload)
            )
        tmp_meta = sdir / f".meta.json.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        try:
            with open(tmp_meta, "w", encoding="utf-8") as f_meta:
                json.dump(meta_payload, f_meta, indent=2)
                f_meta.flush()
                os.fsync(f_meta.fileno())
            os.replace(tmp_meta, meta_path)
            _fsync_dir(sdir)
            committed = True
        except Exception:
            try:
                tmp_meta.unlink(missing_ok=True)
            except Exception:
                pass
            raise

        # Freeze any live writer that saved in-place so future truncate()/append() cannot mutate saved files!
        if freeze_after_commit:
            inplace_pin = SessionGenerationPin(sdir, gen_prefix or "")
            for c in freeze_after_commit:
                if not c._base_readonly:
                    if c._blk_fd >= 0:
                        os.close(c._blk_fd)
                        c._blk_fd = os.open(str(c._blk_file), os.O_RDONLY)
                        _enable_nocache(c._blk_fd)
                    if c._box_fd >= 0:
                        os.close(c._box_fd)
                        c._box_fd = os.open(str(c._box_file), os.O_RDONLY)
                        _enable_nocache(c._box_fd)
                    c._base_readonly = True
                    c._base_n_blocks = c._n_blocks
                if getattr(c, "_gen_pin", None) is None:
                    c._gen_pin = inplace_pin.retain()
            inplace_pin.release()
        keep_rel_paths = [state_file]
        for lm_k in layers_meta:
            rp = lm_k.get("disk_relpath")
            if isinstance(rp, str) and rp:
                keep_rel_paths.extend([f"{rp}.mla.blk", f"{rp}.mla.box"])
        reclaim_superseded_generations(
            sdir,
            active_gen=gen_prefix or "",
            prev_root_files=prev_root_files,
            keep_rel_paths=keep_rel_paths,
        )
        return sdir
    except Exception:
        if (not committed) and gen_prefix is not None:
            shutil.rmtree(gen_root, ignore_errors=True)
        raise
    finally:
        if owns_save_cipher and save_cipher is not None:
            save_cipher.release()


def load_mla_session(
    session_dir: Path,
    refresh_interval: Optional[int] = None,
    *,
    expected_fingerprint: Optional[dict[str, Any]] = None,
    expected_model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    require_encryption: bool = False,
) -> list[HorizonMLACache]:
    """Re-open a persisted self-contained MLA NVMe L4 session immutably (O_RDONLY base + ephemeral delta)."""
    sdir = Path(session_dir)
    meta = json.loads((sdir / "meta.json").read_text(encoding="utf-8"))
    v = meta.get("version")
    if type(v) is not int or v not in (1, 2):
        raise ValueError(
            f"Unsupported MLA session format version={v!r} (expected 2) in {sdir}"
        )
    if "format_version" in meta:
        fv = meta["format_version"]
        if type(fv) is not int or fv not in (1, 2):
            raise ValueError(
                f"Unsupported MLA session format_version={fv!r} (expected 2) in {sdir}"
            )
    if meta.get("family") not in (None, "mla"):
        raise ValueError(
            f"Expected family='mla' in {sdir}, got {meta.get('family')!r}"
        )
    from horizonkv.handoff import require_session_model_fingerprint

    require_session_model_fingerprint(meta, sdir, expected_model_fingerprint)
    enc_meta = meta.get("encryption")
    sc: Optional[Any] = None
    if enc_meta is not None:
        from horizonkv.crypto import L4IntegrityError, L4SessionCipher

        if encryption_key is None:
            raise L4IntegrityError(
                f"MLA session in {sdir} is AES-256-GCM encrypted; pass `encryption_key=...` to load_mla_session()."
            )
        sc = L4SessionCipher.from_metadata(enc_meta, encryption_key)
    elif encryption_key is not None or require_encryption:
        from horizonkv.crypto import L4IntegrityError

        raise L4IntegrityError(
            f"MLA session in {sdir} is unencrypted; refusing downgrade "
            "(encryption_key supplied or require_encryption=True)."
        )

    npz = None
    caches: list[HorizonMLACache] = []
    loaded_gen = extract_generation_name(
        [str(meta.get("state_file", ""))]
        + [
            str(lm.get("disk_relpath", ""))
            for lm in meta.get("layers", [])
            if isinstance(lm, dict)
        ]
    )
    gen_pin: Optional[SessionGenerationPin] = SessionGenerationPin(sdir, loaded_gen)
    try:
        if sc is not None:
            sc.verify_manifest(_canonical_mla_manifest_bytes(meta), enc_meta.get("manifest_mac_hex", ""))

        if expected_fingerprint is not None:
            saved_fp = meta.get("config_fingerprint", {})
            if isinstance(expected_fingerprint, dict):
                if "sha256" in expected_fingerprint:
                    if saved_fp.get("sha256") != expected_fingerprint["sha256"]:
                        raise ValueError(
                            f"MLA session fingerprint mismatch: expected {expected_fingerprint['sha256']!r}, "
                            f"got {saved_fp.get('sha256')!r}"
                        )
                else:
                    saved_model = saved_fp.get("model", {})
                    for k, v in expected_fingerprint.items():
                        actual = saved_fp.get(k, saved_model.get(k))
                        if actual != v:
                            raise ValueError(
                                f"MLA session fingerprint mismatch on {k!r}: expected {v!r}, got {actual!r}"
                            )

        mla_layer_offsets = {int(lm["offset"]) for lm in meta["layers"] if lm.get("type") == "hkv_mla"}
        if len(mla_layer_offsets) > 1:
            raise ValueError(
                f"Refusing to load inconsistent MLA session in {sdir}: layer offsets disagree ({sorted(mla_layer_offsets)})."
            )

        state_file = str(meta.get("state_file", "state.npz.enc" if sc is not None else "state.npz"))
        state_path = _resolve_session_relpath(sdir, state_file)
        if sc is not None:
            from horizonkv.crypto import L4IntegrityError

            raw_enc_npz = state_path.read_bytes()
            exp_sha = meta.get("state_sha256")
            if exp_sha is not None:
                if not hmac.compare_digest(hashlib.sha256(raw_enc_npz).hexdigest(), str(exp_sha)):
                    raise L4IntegrityError(
                        f"MLA state blob SHA-256 mismatch for {state_file!r} (possible swap or tampering)."
                    )
            sid = meta.get("state_save_id")
            raw_npz = sc.decrypt_blob(
                "state_npz", raw_enc_npz, context=str(sid).encode("ascii") if sid else b""
            )
            npz = np.load(io.BytesIO(raw_npz))
        else:
            npz = np.load(state_path)

        for lm in meta["layers"]:
            li = int(lm["layer_idx"])
            if lm["type"] != "hkv_mla":
                caches.append(None)  # type: ignore[arg-type]
                continue
            if "disk_relpath" not in lm:
                raise ValueError(f"MLA session manifest layer {li} missing required 'disk_relpath'.")
            dp = _resolve_session_relpath(sdir, str(lm["disk_relpath"]))
            ri = int(lm["refresh_interval"]) if refresh_interval is None else int(refresh_interval)
            dt = _str_to_dtype(str(lm.get("dtype", "bfloat16")))
            enc = lm.get("tensor_encoding")
            lc = sc.for_layer(li) if sc is not None else None
            c = HorizonMLACache(
                kv_lora_rank=int(lm["d_c"]),
                qk_rope_head_dim=int(lm["d_pe"]),
                sink=int(lm["sink"]),
                hot_window=int(lm["hot_window"]),
                disk_path=None,  # attach existing fds O_RDONLY without O_TRUNC
                box_block_size=int(lm["box_block_size"]),
                box_top_blocks=int(lm["box_top_blocks"]),
                top_tokens=int(lm["top_tokens"]),
                k_per_query=int(lm["k_per_query"]),
                expand_lo=int(lm["expand_lo"]),
                expand_hi=int(lm["expand_hi"]),
                max_l4_tokens=int(lm["max_l4_tokens"]),
                refresh_interval=ri,
                dtype=dt,
                unlink_on_close=False,
                value_residual=bool(lm.get("value_residual", False)),
                cold_quant=str(lm.get("cold_quant", "int8")),
                _session_cipher=sc,
                _layer_cipher=lc,
            )
            caches.append(c)
            if c._layer_cipher is not None and lm.get("crypto_state"):
                c._layer_cipher.restore_state(lm.get("crypto_state"))
            _ensure_nofile(4096)
            c.disk_path = dp
            c._blk_file = Path(f"{dp}.mla.blk")
            c._box_file = Path(f"{dp}.mla.box")
            n_blks = int(lm["n_blocks"])
            need_blk_bytes = n_blks * c._disk_blk_bytes
            need_box_bytes = n_blks * c._disk_box_bytes
            if not c._blk_file.exists() or not c._box_file.exists():
                msg = f"Missing persisted MLA NVMe files for layer {li} at {dp}"
                if c._layer_cipher is not None:
                    from horizonkv.crypto import L4IntegrityError

                    raise L4IntegrityError(msg)
                raise FileNotFoundError(msg)
            if c._blk_file.stat().st_size < need_blk_bytes or c._box_file.stat().st_size < need_box_bytes:
                msg = (
                    f"Corrupt/truncated MLA NVMe files for layer {li}: "
                    f"blk={c._blk_file.stat().st_size} (need {need_blk_bytes}), "
                    f"box={c._box_file.stat().st_size} (need {need_box_bytes})"
                )
                if c._layer_cipher is not None:
                    from horizonkv.crypto import L4IntegrityError

                    raise L4IntegrityError(msg)
                raise ValueError(msg)
            # Open persisted base files strictly O_RDONLY so snapshots stay immutable and concurrent
            # resumes NEVER reuse saved GCM nonces (spills route to isolated ephemeral-key delta files)!
            c._blk_fd = os.open(str(c._blk_file), os.O_RDONLY)
            c._box_fd = os.open(str(c._box_file), os.O_RDONLY)
            _enable_nocache(c._blk_fd)
            _enable_nocache(c._box_fd)
            c._owns_fds = True
            c._base_readonly = True
            c._base_n_blocks = n_blks
            c._gen_pin = gen_pin.retain()
            c._init_tail_buffers()

            c.offset = int(lm["offset"])
            c.n_sink = int(lm["n_sink"])
            c.hot_start = int(lm["hot_start"])
            c._n_cold = int(lm["n_cold"])
            c._n_blocks = n_blks
            c._tail_n = int(lm["tail_n"])

            if f"L{li:02d}_mu_c" in npz and f"L{li:02d}_mu_pe" in npz:
                c._mu_c = np.array(npz[f"L{li:02d}_mu_c"], dtype=np.float32)
                c._mu_pe = np.array(npz[f"L{li:02d}_mu_pe"], dtype=np.float32)

            c.sink_c = _lossless_np_to_mx(npz[f"L{li:02d}_sink_c"], c.dtype, enc)
            c.sink_pe = _lossless_np_to_mx(npz[f"L{li:02d}_sink_pe"], c.dtype, enc)
            c.hot_c = _lossless_np_to_mx(npz[f"L{li:02d}_hot_c"], c.dtype, enc)
            c.hot_pe = _lossless_np_to_mx(npz[f"L{li:02d}_hot_pe"], c.dtype, enc)
            c.hot_pos = mx.array(npz[f"L{li:02d}_hot_pos"], dtype=mx.int32)

            if bool(lm.get("has_dec", False)) and f"L{li:02d}_dec_c" in npz:
                c._dec_c = _lossless_np_to_mx(npz[f"L{li:02d}_dec_c"], c.dtype, enc)
                c._dec_pe = _lossless_np_to_mx(npz[f"L{li:02d}_dec_pe"], c.dtype, enc)
                c._dec_age = int(lm.get("dec_age", 0))
            else:
                c._dec_c = None
                c._dec_pe = None
                c._dec_age = 0

            if c._tail_n > 0:
                tn = c._tail_n
                if c._wht_bits > 0:
                    c._tail_c_wht[:tn] = npz[f"L{li:02d}_tail_c_wht"]
                    c._tail_pe_wht[:tn] = npz[f"L{li:02d}_tail_pe_wht"]
                else:
                    c._tail_c[:tn] = npz[f"L{li:02d}_tail_c"]
                    c._tail_pe[:tn] = npz[f"L{li:02d}_tail_pe"]
                    c._tail_cs[:tn] = npz[f"L{li:02d}_tail_cs"]
                    c._tail_ps[:tn] = npz[f"L{li:02d}_tail_ps"]
                c._tail_pos[:tn] = npz[f"L{li:02d}_tail_pos"]
    except Exception:
        for opened in caches:
            if opened is not None:
                try:
                    opened.close()
                except Exception:
                    pass
        raise
    finally:
        if npz is not None:
            npz.close()
        if gen_pin is not None:
            gen_pin.release()
        if sc is not None:
            sc.release()
    return caches
