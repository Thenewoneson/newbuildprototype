"""Portable HIP (AMD ROCm) / CUDA (NVIDIA) Split-K INT8 FlashDecode wrapper.

Compiles ``horizonkv/csrc/flash_decode_int8.cu`` lazily via
``torch.utils.cpp_extension.load`` when running on a CUDA/ROCm GPU with
``head_dim in {64, 128, 256}``, and falls back to exact float32 PyTorch
reference attention on CPU or unsupported head dimensions. Set
``HKV_REQUIRE_NATIVE_FLASH_DECODE=1`` to raise instead of falling back if the
native extension fails to build.
"""

from __future__ import annotations

import math
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any, Optional

import torch

__all__ = [
    "SUPPORTED_NATIVE_HEAD_DIMS",
    "flash_decode_int8_cuda",
    "flash_decode_int8_reference",
    "has_native_flash_decode_ext",
]

SUPPORTED_NATIVE_HEAD_DIMS: tuple[int, ...] = (64, 128, 256)

_EXT_LOCK = threading.Lock()
_EXT_MODULE: Optional[Any] = None
_EXT_LOAD_FAILED = False
_EXT_LOAD_ERROR_MSG: Optional[str] = None


def _raise_if_required(err_msg: Optional[str]) -> None:
    if os.environ.get("HKV_REQUIRE_NATIVE_FLASH_DECODE") == "1":
        detail = f": {err_msg}" if err_msg else ""
        raise RuntimeError(f"HorizonKV native HIP/CUDA FlashDecode extension failed to load{detail}")


def _load_ext() -> Optional[Any]:
    global _EXT_MODULE, _EXT_LOAD_FAILED, _EXT_LOAD_ERROR_MSG
    if _EXT_MODULE is not None:
        return _EXT_MODULE
    if _EXT_LOAD_FAILED:
        _raise_if_required(_EXT_LOAD_ERROR_MSG)
        return None
    with _EXT_LOCK:
        if _EXT_MODULE is not None:
            return _EXT_MODULE
        if _EXT_LOAD_FAILED:
            _raise_if_required(_EXT_LOAD_ERROR_MSG)
            return None
        if not torch.cuda.is_available():
            return None
        try:
            from torch.utils.cpp_extension import load

            src = Path(__file__).resolve().parent / "csrc" / "flash_decode_int8.cu"
            extra_cuda_cflags = ["-DUSE_CUDA=1"] if sys.platform == "win32" else None
            _EXT_MODULE = load(
                name="horizonkv_flash_decode_int8",
                sources=[str(src)],
                extra_cuda_cflags=extra_cuda_cflags,
                verbose=False,
            )
            return _EXT_MODULE
        except Exception as exc:
            _EXT_LOAD_FAILED = True
            _EXT_LOAD_ERROR_MSG = repr(exc)
            if os.environ.get("HKV_REQUIRE_NATIVE_FLASH_DECODE") == "1":
                raise RuntimeError(
                    f"HorizonKV native HIP/CUDA FlashDecode extension failed to load: {_EXT_LOAD_ERROR_MSG}"
                ) from exc
            warnings.warn(
                f"HorizonKV native HIP/CUDA FlashDecode extension failed to load ({_EXT_LOAD_ERROR_MSG}); "
                "falling back to PyTorch reference attention.",
                RuntimeWarning,
                stacklevel=2,
            )
            return None


def has_native_flash_decode_ext() -> bool:
    """Return True if the native HIP/CUDA Split-K INT8 kernel loaded cleanly."""
    return _load_ext() is not None


def flash_decode_int8_reference(
    q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    sm_scale: Optional[float] = None,
    *,
    res_v: Optional[torch.Tensor] = None,
    res_log_z: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Exact float32 PyTorch reference for single-token INT8 GQA decode (+ optional 1-slot residual)."""
    if (res_v is None) != (res_log_z is None):
        raise ValueError("res_v and res_log_z must either both be provided or both be None")
    n_q_heads, head_dim = q.shape
    n_active, n_kv_heads, _ = k_q.shape
    if n_q_heads <= 0 or n_kv_heads <= 0 or (n_q_heads % n_kv_heads) != 0:
        raise ValueError(
            f"n_q_heads ({n_q_heads}) must be a positive multiple of n_kv_heads ({n_kv_heads})"
        )
    has_res = res_v is not None and res_log_z is not None
    if n_active == 0:
        if has_res:
            rv = res_v.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, head_dim)
            rlz = res_log_z.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, 1)
            return torch.where(torch.isfinite(rlz), rv, torch.zeros_like(rv))
        return torch.zeros((n_q_heads, head_dim), device=q.device, dtype=torch.float32)

    scale = (1.0 / math.sqrt(float(head_dim))) if sm_scale is None else float(sm_scale)
    gqa_group = n_q_heads // n_kv_heads

    with torch.amp.autocast(device_type=q.device.type, enabled=False):
        qf = q.to(torch.float32)
        kf = k_q.to(torch.float32) * k_sc.to(torch.float32).unsqueeze(-1)
        vf = v_q.to(torch.float32) * v_sc.to(torch.float32).unsqueeze(-1)

        if gqa_group > 1:
            kf = kf.repeat_interleave(gqa_group, dim=1)
            vf = vf.repeat_interleave(gqa_group, dim=1)

        scores = torch.einsum("hd,thd->ht", qf, kf) * scale
        if not has_res:
            probs = torch.softmax(scores, dim=-1)
            return torch.einsum("ht,thd->hd", probs, vf)

        m_e = scores.max(dim=-1, keepdim=True).values
        exp_e = torch.exp(scores - m_e)
        l_e = exp_e.sum(dim=-1, keepdim=True)
        num_e = torch.einsum("ht,thd->hd", exp_e, vf)

        rv = res_v.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, head_dim)
        rlz = res_log_z.to(device=q.device, dtype=torch.float32).reshape(n_q_heads, 1)
        valid_res = torch.isfinite(rlz)
        safe_rlz = torch.where(valid_res, rlz, m_e)
        m_both = torch.maximum(m_e, safe_rlz)
        scale_e = torch.exp(m_e - m_both)
        w_r = torch.where(valid_res, torch.exp(safe_rlz - m_both), torch.zeros_like(m_both))
        den = torch.clamp(l_e * scale_e + w_r, min=1e-30)
        return (num_e * scale_e + rv * w_r) / den


def flash_decode_int8_cuda(
    q: torch.Tensor,
    k_q: torch.Tensor,
    v_q: torch.Tensor,
    k_sc: torch.Tensor,
    v_sc: torch.Tensor,
    *,
    sm_scale: Optional[float] = None,
    split_k: int = 8,
    res_v: Optional[torch.Tensor] = None,
    res_log_z: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Single-token Split-K INT8 GQA FlashDecode on HIP/CUDA with optional fused 1-slot residual."""
    if (res_v is None) != (res_log_z is None):
        raise ValueError("res_v and res_log_z must either both be provided or both be None")
    head_dim = int(q.shape[-1])
    scale = (1.0 / math.sqrt(float(head_dim))) if sm_scale is None else float(sm_scale)
    has_res = res_v is not None and res_log_z is not None

    empty_mixed_dev = int(k_q.shape[0]) == 0 and (
        k_q.device != q.device
        or v_q.device != q.device
        or k_sc.device != q.device
        or v_sc.device != q.device
    )
    if q.is_cuda and head_dim in SUPPORTED_NATIVE_HEAD_DIMS and not empty_mixed_dev:
        ext = _load_ext()
        if ext is not None:
            if has_res:
                assert res_v is not None and res_log_z is not None
                n_q_heads = int(q.shape[0])
                rv_2d = res_v.to(device=q.device).reshape(n_q_heads, head_dim)
                rlz_1d = res_log_z.to(device=q.device).reshape(n_q_heads)
                if hasattr(ext, "flash_decode_int8_res"):
                    return ext.flash_decode_int8_res(
                        q, k_q, v_q, k_sc, v_sc, rv_2d, rlz_1d, scale, int(split_k)
                    )
                if head_dim == 128 and hasattr(ext, "flash_decode_int8_d128_res"):
                    return ext.flash_decode_int8_d128_res(
                        q, k_q, v_q, k_sc, v_sc, rv_2d, rlz_1d, scale, int(split_k)
                    )
            else:
                if hasattr(ext, "flash_decode_int8"):
                    return ext.flash_decode_int8(q, k_q, v_q, k_sc, v_sc, scale, int(split_k))
                if head_dim == 128 and hasattr(ext, "flash_decode_int8_d128"):
                    return ext.flash_decode_int8_d128(q, k_q, v_q, k_sc, v_sc, scale, int(split_k))

    return flash_decode_int8_reference(
        q, k_q, v_q, k_sc, v_sc, sm_scale=scale, res_v=res_v, res_log_z=res_log_z
    )
