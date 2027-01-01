"""Zero-MLX streaming writer for HorizonKV Qwen4 v2 handoff sessions (Issue #27).

Allows any fast CUDA / ROCm / PyTorch / NumPy prefill engine (without Apple MLX
installed) to stream full-attention cold KV blocks, QSAIndexer block keys,
Level-2 outward-rounded Super-Boxes, hot/tail windows, and GatedDeltaNet linear
states into a bit-exact ``horizonkv_qwen4_session`` (``version = 2``) matching
``SESSION_FORMAT.md`` Section 2 and ``save_qwen4_session()`` /
``load_qwen4_session()``.

Supports:
  - Strictly O(1) host RAM streaming per layer (buffers only ``< sbox_size``
    trailing fp16 indexer keys in memory, ``< 16 KiB`` at ``sbox_size=64, Di=128``).
  - Lossless ``bfloat16`` hot/tail/linear serialization (raw ``uint16`` bits,
    automatically extracted from ``torch.bfloat16`` tensors or explicit
    ``(uint16_ndarray, "bfloat16")`` tuples).
  - Optional per-session hardware AES-256-GCM AEAD encryption (matching
    ``horizonkv/crypto.py``, including 16 KiB encrypted ``.idx`` Super-Box pages,
    ``state.npz.enc``, and HMAC-SHA256 signed ``meta.json``).
  - Atomic ``gen_<id>/`` generation-isolated replacement and crash-safe rollback.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence, Union

import numpy as np

from horizonkv._gen_gc import SessionGenerationPin, SessionWriterLock, reclaim_superseded_generations
from horizonkv.handoff import normalize_model_fingerprint

__all__ = [
    "Qwen4HandoffWriter",
    "quantize_qwen4_kv_blocks",
    "pack_qwen4_sboxes",
]

_O_BIN = getattr(os, "O_BINARY", 0)
_FP16_MIN_POS = float(np.nextafter(np.float16(0.0), np.float16(np.inf)))
_FP16_MAX = 65504.0


def _write_all_fd(fd: int, data: bytes | bytearray | memoryview) -> None:
    mv = memoryview(data)
    total = len(mv)
    written = 0
    while written < total:
        n = os.write(fd, mv[written:])
        if n <= 0:
            raise OSError(f"Short write on fd={fd}: wrote {written}/{total} bytes")
        written += n


def _fsync_dir(directory: Path) -> None:
    if os.name == "nt":
        return
    try:
        dfd = os.open(str(directory), os.O_RDONLY)
        try:
            os.fsync(dfd)
        finally:
            os.close(dfd)
    except Exception:
        pass


def _fp16_scale_ceil(amax: np.ndarray) -> np.ndarray:
    """Compute float16 scale s >= amax / 127.0 so 127 * float64(s) >= amax (zero underestimation)."""
    amax_f64 = np.asarray(amax, dtype=np.float64)
    raw = np.maximum(amax_f64 / 127.0, _FP16_MIN_POS).astype(np.float16)
    for _ in range(4):
        under = (raw.astype(np.float64) * 127.0) < amax_f64
        if not np.any(under):
            break
        raw = np.where(under, np.nextafter(raw, np.float16(np.inf)), raw)
    return raw


def _canonical_qwen4_manifest_bytes(payload: Mapping[str, Any]) -> bytes:
    clean = dict(payload)
    enc = clean.get("encryption")
    if isinstance(enc, dict):
        enc_c = dict(enc)
        enc_c.pop("manifest_mac_hex", None)
        clean["encryption"] = enc_c
    return json.dumps(clean, sort_keys=True, separators=(",", ":")).encode("utf-8")


def _is_torch_tensor(x: Any) -> bool:
    cls = type(x)
    return cls.__module__.split(".", 1)[0] == "torch" and hasattr(x, "detach") and hasattr(x, "cpu")


def _to_float32_np(x: Any) -> np.ndarray:
    """Convert a NumPy array, torch.Tensor (including bfloat16), or array-like to float32 ndarray."""
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str):
        arr_u, dt_s = x
        if "bfloat16" in dt_s and np.asarray(arr_u).dtype == np.uint16:
            u32 = np.asarray(arr_u, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
            return u32.view(np.float32)
        return np.asarray(arr_u, dtype=np.float32)
    if _is_torch_tensor(x):
        return x.detach().cpu().to(dtype=x.new_empty(0).float().dtype).numpy()
    return np.asarray(x, dtype=np.float32)


def _to_float16_np(x: Any) -> np.ndarray:
    """Convert a NumPy array, torch.Tensor (including bfloat16), or array-like to float16 ndarray."""
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str):
        return _to_float32_np(x).astype(np.float16)
    if _is_torch_tensor(x):
        t = x.detach().cpu()
        if "bfloat16" in str(t.dtype):
            return t.float().numpy().astype(np.float16)
        return t.numpy().astype(np.float16, copy=False)
    return np.asarray(x, dtype=np.float16)


def _raw_array_shape(x: Any) -> tuple[int, ...]:
    """Return tuple shape of a NumPy array, torch.Tensor, or `(arr, dtype_str)` tuple without copying."""
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str):
        arr = x[0]
        if hasattr(arr, "shape"):
            return tuple(int(d) for d in arr.shape)
        return tuple(int(d) for d in np.asarray(arr).shape)
    if hasattr(x, "shape"):
        return tuple(int(d) for d in x.shape)
    return tuple(int(d) for d in np.asarray(x).shape)


def _slice_axis_preserving_tag(x: Any, axis: int, start: int, stop: int) -> Any:
    """Slice ``x`` along ``axis`` on the source device/buffer without copying the full tensor."""
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str):
        arr, dt_s = x
        return (_slice_axis_preserving_tag(arr, axis, start, stop), dt_s)
    if not hasattr(x, "shape"):
        x = np.asarray(x)
    idx = [slice(None)] * len(x.shape)
    idx[axis] = slice(start, stop)
    return x[tuple(idx)]


def _to_lossless_np(x: Any) -> tuple[np.ndarray, str]:
    """Losslessly serialize a tensor/array for Qwen4 ``state.npz`` (bfloat16 stored as raw uint16 bits)."""
    if isinstance(x, tuple) and len(x) == 2 and isinstance(x[1], str):
        arr, dt_s = x
        arr_np = np.ascontiguousarray(np.asarray(arr))
        if "bfloat16" in dt_s and arr_np.dtype != np.uint16:
            raise ValueError(
                f"Explicit bfloat16 tuple requires uint16 raw bit storage, got dtype={arr_np.dtype}"
            )
        return arr_np.copy(), dt_s
    if _is_torch_tensor(x):
        t = x.detach().cpu().contiguous()
        dt_s = str(t.dtype).replace("torch.", "")
        if dt_s == "bfloat16":
            import torch

            return t.view(torch.uint16).numpy().copy(), "bfloat16"
        return t.numpy().copy(), dt_s
    arr_np = np.ascontiguousarray(np.asarray(x))
    return arr_np.copy(), str(arr_np.dtype)


def _qwen4_kv_dtype(n_kv_heads: int, compress_ratio: int, head_dim: int) -> np.dtype:
    return np.dtype(
        [
            ("k", np.int8, (n_kv_heads, compress_ratio, head_dim)),
            ("v", np.int8, (n_kv_heads, compress_ratio, head_dim)),
            ("ks", np.float16, (n_kv_heads, compress_ratio)),
            ("vs", np.float16, (n_kv_heads, compress_ratio)),
        ],
        align=False,
    )


def _qwen4_sbox_dtype(idx_dim: int) -> np.dtype:
    return np.dtype(
        [
            ("bmin", np.int8, (idx_dim,)),
            ("bmax", np.int8, (idx_dim,)),
            ("bscale", np.float16),
            ("pad", np.uint16),
        ],
        align=False,
    )


def quantize_qwen4_kv_blocks(
    k_blk: Any,
    v_blk: Any,
    *,
    n_kv_heads: int,
    compress_ratio: int,
    head_dim: int,
) -> np.ndarray:
    """Quantize post-RoPE ``(k_blk, v_blk)`` into packed Qwen4 ``.kv`` structured records.

    Accepts shapes ``(1, G, nb*r, D)`` or ``(G, nb*r, D)`` and matches
    ``HorizonQwen4LayerCache.append_blocks()`` bit-for-bit.
    """
    kf_raw = _to_float32_np(k_blk)
    vf_raw = _to_float32_np(v_blk)
    if kf_raw.ndim == 4:
        if kf_raw.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D k_blk, got shape {kf_raw.shape}")
        kf_raw = kf_raw[0]
    if vf_raw.ndim == 4:
        if vf_raw.shape[0] != 1:
            raise ValueError(f"Expected batch size 1 for 4D v_blk, got shape {vf_raw.shape}")
        vf_raw = vf_raw[0]
    if kf_raw.ndim != 3 or vf_raw.ndim != 3:
        raise ValueError(f"k_blk and v_blk must be 3D (G, T, D) or 4D (1, G, T, D), got {kf_raw.shape}, {vf_raw.shape}")
    if kf_raw.shape != vf_raw.shape:
        raise ValueError(f"k_blk shape {kf_raw.shape} != v_blk shape {vf_raw.shape}")

    G, T, D = kf_raw.shape
    if G != n_kv_heads or D != head_dim:
        raise ValueError(f"Expected (G={n_kv_heads}, T, D={head_dim}), got {kf_raw.shape}")
    if T % compress_ratio != 0:
        raise ValueError(f"Cold block token count {T} is not divisible by compress_ratio={compress_ratio}")

    nb = T // compress_ratio
    kv_dt = _qwen4_kv_dtype(G, compress_ratio, D)
    if nb == 0:
        return np.empty((0,), dtype=kv_dt)

    # Reshape (G, nb*r, D) -> (nb, G, r, D) in float32
    kf = kf_raw.reshape(G, nb, compress_ratio, D).transpose(1, 0, 2, 3)
    vf = vf_raw.reshape(G, nb, compress_ratio, D).transpose(1, 0, 2, 3)

    lo_f32 = np.float32(_FP16_MIN_POS)
    hi_f32 = np.float32(_FP16_MAX)
    inv127 = np.float32(127.0)

    ks = np.clip(np.max(np.abs(kf), axis=-1, keepdims=True) / inv127, lo_f32, hi_f32).astype(np.float16)
    ki = np.clip(np.rint(kf / ks.astype(np.float32)), np.float32(-127.0), np.float32(127.0)).astype(np.int8)
    vs = np.clip(np.max(np.abs(vf), axis=-1, keepdims=True) / inv127, lo_f32, hi_f32).astype(np.float16)
    vi = np.clip(np.rint(vf / vs.astype(np.float32)), np.float32(-127.0), np.float32(127.0)).astype(np.int8)

    recs = np.empty((nb,), dtype=kv_dt)
    recs["k"] = ki
    recs["v"] = vi
    recs["ks"] = ks[..., 0]
    recs["vs"] = vs[..., 0]
    return recs


def pack_qwen4_sboxes(idx_keys_fp16: np.ndarray, *, sbox_size: int = 64) -> np.ndarray:
    """Pack complete ``sbox_size``-block groups of fp16 QSAIndexer keys into outward-rounded ``.sbox`` records.

    Matches ``HorizonQwen4LayerCache._append_sbox_keys()`` bit-for-bit, including
    ``_fp16_scale_ceil``, float32 outward-rounding verification, and ``pad = 0`` (``uint16``).
    """
    arr = np.ascontiguousarray(idx_keys_fp16, dtype=np.float16)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D (N, idx_dim) array, got shape {arr.shape}")
    n_tot, idx_dim = arr.shape
    if sbox_size <= 0:
        raise ValueError(f"sbox_size must be >= 1, got {sbox_size}")
    if n_tot % sbox_size != 0:
        raise ValueError(f"Expected multiple of sbox_size={sbox_size} keys, got {n_tot}")

    n_new = n_tot // sbox_size
    sbox_dt = _qwen4_sbox_dtype(idx_dim)
    if n_new == 0:
        return np.empty((0,), dtype=sbox_dt)

    grp = arr.reshape(n_new, sbox_size, idx_dim).astype(np.float64)
    xmin = grp.min(axis=1)
    xmax = grp.max(axis=1)
    amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=1)
    bscale = _fp16_scale_ceil(amax)
    s_f64 = bscale.astype(np.float64)[:, None]
    s_f32 = bscale.astype(np.float32)[:, None]

    bmin = np.clip(np.floor(xmin / s_f64), -127.0, 127.0).astype(np.int8)
    bmax = np.clip(np.ceil(xmax / s_f64), -127.0, 127.0).astype(np.int8)

    # IEEE-754 outward-rounding verification guard in float32
    bad_lo = (bmin.astype(np.float32) * s_f32) > xmin.astype(np.float32)
    if np.any(bad_lo):
        bmin = np.where(bad_lo, np.maximum(bmin.astype(np.int16) - 1, -127), bmin).astype(np.int8)
    bad_hi = (bmax.astype(np.float32) * s_f32) < xmax.astype(np.float32)
    if np.any(bad_hi):
        bmax = np.where(bad_hi, np.minimum(bmax.astype(np.int16) + 1, 127), bmax).astype(np.int8)

    srecs = np.empty((n_new,), dtype=sbox_dt)
    srecs["bmin"] = bmin
    srecs["bmax"] = bmax
    srecs["bscale"] = bscale
    srecs["pad"] = 0
    return srecs


@dataclass
class _FullAttnLayerState:
    layer_idx: int
    n_kv_heads: int
    head_dim: int
    idx_dim: int
    compress_ratio: int
    sbox_size: int
    hot_window: int
    refresh_interval: int
    refresh_phase: Optional[int]
    flush_phase: Optional[int]
    async_prefetch: bool
    dtype: str
    rel_disk_prefix: str
    kv_path: Path
    idx_path: Path
    sbox_path: Path
    kv_tmp: Path
    idx_tmp: Path
    sbox_tmp: Path
    kv_fd: int
    idx_fd: int
    sbox_fd: int
    kv_bytes: int
    idx_bytes: int
    sbox_bytes: int
    idx_page_plain_bytes: int
    layer_cipher: Optional[Any]
    n_blocks: int = 0
    n_sboxes: int = 0
    sbox_tail: np.ndarray = field(init=False)
    sbox_tail_n: int = 0
    offset: Optional[int] = None
    hot_start: int = 0
    dec_max_pos: int = -1
    dec_age: int = 0
    hot_arrays: dict[str, tuple[np.ndarray, Optional[str]]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.sbox_tail = np.empty((self.sbox_size, self.idx_dim), dtype=np.float16)


class Qwen4HandoffWriter:
    """Streaming, zero-MLX exporter for HorizonKV Qwen4 v2 sessions (``SESSION_FORMAT.md``).

    Intended for external CUDA / ROCm / PyTorch / vLLM / SGLang prefill engines
    handing off a prefilled Qwen4 session to HorizonKV's decode path (Issue #27).
    """

    def __init__(
        self,
        session_dir: str | Path,
        *,
        num_layers: int,
        model_id: str = "",
        model_fingerprint: Optional[Union[str, Mapping[str, Any], Any]] = None,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    ) -> None:
        if type(num_layers) is not int or num_layers <= 0:
            raise ValueError(f"num_layers must be a positive int, got {num_layers!r}")

        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.num_layers = num_layers
        self.model_id = str(model_id)
        self._norm_fp = (
            normalize_model_fingerprint(model_fingerprint) if model_fingerprint is not None else None
        )

        self._cipher: Optional[Any] = None
        if encryption_key is not None:
            from horizonkv.crypto import L4SessionCipher

            self._cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)

        # Always stage into a unique pinned generation directory so concurrent initial or
        # replacement writers never collide on destination filenames or get reclaimed mid-write.
        self._gen_rel = f"gen_{uuid.uuid4().hex[:12]}"
        self._target_dir = self.session_dir / self._gen_rel
        # Acquire a strict cross-process staging pin BEFORE creating the directory so concurrent reclaimers see it.
        self._gen_pin: Optional[SessionGenerationPin] = SessionGenerationPin(
            self.session_dir, self._gen_rel, strict_cross_process=True
        )
        try:
            self._target_dir.mkdir(parents=True, exist_ok=True)
        except Exception:
            self._gen_pin.release()
            self._gen_pin = None
            raise

        self._full_layers: dict[int, _FullAttnLayerState] = {}
        self._linear_layers: dict[int, tuple[int, dict[int, tuple[np.ndarray, str]]]] = {}
        self._finalized = False
        self._closed = False
        self._created_tmp_files: list[Path] = []
        self._created_dst_files: list[Path] = []

    def __enter__(self) -> "Qwen4HandoffWriter":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if not self._finalized:
            self.abort()
        else:
            self.close()

    def _require_open(self) -> None:
        if self._finalized:
            raise RuntimeError("Qwen4HandoffWriter has already been finalized.")
        if self._closed:
            raise RuntimeError("Qwen4HandoffWriter has been closed/aborted.")

    def _validate_layer_idx(self, layer_idx: int) -> int:
        if type(layer_idx) is not int or not (0 <= layer_idx < self.num_layers):
            raise ValueError(f"layer_idx must be an int in [0, {self.num_layers}), got {layer_idx!r}")
        return layer_idx

    def configure_full_attn_layer(
        self,
        layer_idx: int,
        *,
        n_kv_heads: int,
        head_dim: int,
        idx_dim: int,
        compress_ratio: int = 4,
        sbox_size: int = 64,
        hot_window: int = 512,
        refresh_interval: int = 16,
        refresh_phase: Optional[int] = None,
        flush_phase: Optional[int] = None,
        async_prefetch: bool = True,
        dtype: str = "bfloat16",
    ) -> None:
        """Register a full-attention layer and open its streaming cold archive files."""
        self._require_open()
        li = self._validate_layer_idx(layer_idx)
        if li in self._full_layers or li in self._linear_layers:
            raise ValueError(f"Layer {li} is already configured.")

        for name, val in (
            ("n_kv_heads", n_kv_heads),
            ("head_dim", head_dim),
            ("idx_dim", idx_dim),
            ("compress_ratio", compress_ratio),
            ("sbox_size", sbox_size),
            ("hot_window", hot_window),
            ("refresh_interval", refresh_interval),
        ):
            if type(val) is not int or val <= 0:
                raise ValueError(f"{name} must be a positive int, got {val!r}")

        rel_prefix = f"{self._gen_rel}/L{li:02d}" if self._gen_rel else f"L{li:02d}"
        dst_base = self.session_dir / rel_prefix
        kv_path = Path(f"{dst_base}.kv")
        idx_path = Path(f"{dst_base}.idx")
        sbox_path = Path(f"{dst_base}.sbox")

        tag = uuid.uuid4().hex[:8]
        kv_tmp = kv_path.with_name(f".{kv_path.name}.tmp_{tag}")
        idx_tmp = idx_path.with_name(f".{idx_path.name}.tmp_{tag}")
        sbox_tmp = sbox_path.with_name(f".{sbox_path.name}.tmp_{tag}")

        flags = os.O_CREAT | os.O_WRONLY | os.O_TRUNC | _O_BIN
        kv_fd = idx_fd = sbox_fd = -1
        try:
            kv_fd = os.open(str(kv_tmp), flags, 0o600)
            self._created_tmp_files.append(kv_tmp)
            idx_fd = os.open(str(idx_tmp), flags, 0o600)
            self._created_tmp_files.append(idx_tmp)
            sbox_fd = os.open(str(sbox_tmp), flags, 0o600)
            self._created_tmp_files.append(sbox_tmp)
        except Exception:
            for fd in (kv_fd, idx_fd, sbox_fd):
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
            for p in (kv_tmp, idx_tmp, sbox_tmp):
                p.unlink(missing_ok=True)
            raise

        kv_bytes = int(_qwen4_kv_dtype(n_kv_heads, compress_ratio, head_dim).itemsize)
        idx_bytes = 2 * idx_dim
        sbox_bytes = int(_qwen4_sbox_dtype(idx_dim).itemsize)
        idx_page_plain_bytes = sbox_size * idx_bytes
        layer_cipher = self._cipher.for_layer(li) if self._cipher is not None else None

        self._full_layers[li] = _FullAttnLayerState(
            layer_idx=li,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
            idx_dim=idx_dim,
            compress_ratio=compress_ratio,
            sbox_size=sbox_size,
            hot_window=hot_window,
            refresh_interval=refresh_interval,
            refresh_phase=refresh_phase,
            flush_phase=flush_phase,
            async_prefetch=bool(async_prefetch),
            dtype=str(dtype),
            rel_disk_prefix=rel_prefix,
            kv_path=kv_path,
            idx_path=idx_path,
            sbox_path=sbox_path,
            kv_tmp=kv_tmp,
            idx_tmp=idx_tmp,
            sbox_tmp=sbox_tmp,
            kv_fd=kv_fd,
            idx_fd=idx_fd,
            sbox_fd=sbox_fd,
            kv_bytes=kv_bytes,
            idx_bytes=idx_bytes,
            sbox_bytes=sbox_bytes,
            idx_page_plain_bytes=idx_page_plain_bytes,
            layer_cipher=layer_cipher,
        )

    def set_linear_layer_state(self, layer_idx: int, slots: Sequence[Any]) -> None:
        """Record a linear (GatedDeltaNet / ArraysCache) layer's recurrent state slots."""
        self._require_open()
        li = self._validate_layer_idx(layer_idx)
        if li in self._full_layers:
            raise ValueError(f"Layer {li} is already configured as a full-attention layer.")
        encoded: dict[int, tuple[np.ndarray, str]] = {}
        for si, val in enumerate(slots):
            if val is not None:
                encoded[si] = _to_lossless_np(val)
        self._linear_layers[li] = (len(slots), encoded)

    def append_cold_blocks(
        self,
        layer_idx: int,
        k_blk: Any,
        v_blk: Any,
        idx_blk: Any,
    ) -> int:
        """Quantize and stream ``nb`` complete ``compress_ratio``-token cold blocks to disk.

        Args:
            layer_idx: Full-attention layer index registered via ``configure_full_attn_layer``.
            k_blk: Post-RoPE keys of shape ``(1, G, nb*r, D)`` or ``(G, nb*r, D)``.
            v_blk: Values of shape ``(1, G, nb*r, D)`` or ``(G, nb*r, D)``.
            idx_blk: Compressed QSAIndexer block keys of shape ``(1, nb, Di)`` or ``(nb, Di)``.

        Returns:
            Number of blocks appended (``nb``).
        """
        self._require_open()
        li = self._validate_layer_idx(layer_idx)
        st = self._full_layers.get(li)
        if st is None:
            raise KeyError(f"Full-attention layer {li} not configured; call configure_full_attn_layer first.")

        idx_np = _to_float16_np(idx_blk)
        if idx_np.ndim == 3:
            if idx_np.shape[0] != 1:
                raise ValueError(f"Expected batch size 1 for 3D idx_blk, got shape {idx_np.shape}")
            idx_np = idx_np[0]
        if idx_np.ndim != 2 or idx_np.shape[1] != st.idx_dim:
            raise ValueError(
                f"Layer {li} idx_blk must have shape (nb, {st.idx_dim}) or (1, nb, {st.idx_dim}), "
                f"got {idx_np.shape}"
            )
        idx_np = np.ascontiguousarray(idx_np, dtype=np.float16)
        nb = int(idx_np.shape[0])

        kv_recs = quantize_qwen4_kv_blocks(
            k_blk,
            v_blk,
            n_kv_heads=st.n_kv_heads,
            compress_ratio=st.compress_ratio,
            head_dim=st.head_dim,
        )
        if int(kv_recs.shape[0]) != nb:
            raise ValueError(
                f"Layer {li} block count mismatch: k_blk/v_blk have {kv_recs.shape[0]} blocks "
                f"but idx_blk has {nb} blocks."
            )
        if nb == 0:
            return 0

        kv_b = kv_recs.tobytes()
        try:
            if st.layer_cipher is not None:
                kv_b = st.layer_cipher.encrypt_records("kv", st.n_blocks, kv_b, st.kv_bytes)
                _write_all_fd(st.kv_fd, kv_b)
            else:
                _write_all_fd(st.kv_fd, kv_b)
                _write_all_fd(st.idx_fd, idx_np.tobytes())
            st.n_blocks += nb

            # Streaming Level-2 outward-rounded Super-Boxes (and 16 KiB encrypted .idx pages when encrypted)
            sb = st.sbox_size
            if st.sbox_tail_n > 0:
                comb = np.concatenate([st.sbox_tail[: st.sbox_tail_n], idx_np], axis=0)
            else:
                comb = idx_np
            tot = int(comb.shape[0])
            n_new = tot // sb
            rem = tot % sb
            if n_new > 0:
                n_fl = n_new * sb
                srecs = pack_qwen4_sboxes(comb[:n_fl], sbox_size=sb)
                sb_b = srecs.tobytes()
                if st.layer_cipher is not None:
                    idx_pages_plain = np.ascontiguousarray(comb[:n_fl], dtype=np.float16).tobytes()
                    idx_pages_enc = st.layer_cipher.encrypt_records(
                        "idx_page", st.n_sboxes, idx_pages_plain, st.idx_page_plain_bytes
                    )
                    _write_all_fd(st.idx_fd, idx_pages_enc)
                    sb_b = st.layer_cipher.encrypt_records("sbox", st.n_sboxes, sb_b, st.sbox_bytes)
                _write_all_fd(st.sbox_fd, sb_b)
                st.n_sboxes += n_new
            if rem > 0:
                st.sbox_tail[:rem] = comb[n_new * sb :]
            st.sbox_tail_n = rem
        except Exception:
            # Fail closed on partial disk writes so the writer cannot retry or finalize a corrupt archive.
            self.abort()
            raise
        return nb

    def set_full_attn_hot_state(
        self,
        layer_idx: int,
        *,
        offset: int,
        hot_start: Optional[int] = None,
        hot_k: Any = None,
        hot_v: Any = None,
        kv_tail_k: Any = None,
        kv_tail_v: Any = None,
        idx_tail: Any = None,
        dec_k: Any = None,
        dec_v: Any = None,
        dec_pos: Any = None,
        dec_max_pos: int = -1,
        dec_age: int = 0,
    ) -> None:
        """Set O(1) GPU hot window, sub-block tails, and optional cached decode working set."""
        self._require_open()
        li = self._validate_layer_idx(layer_idx)
        st = self._full_layers.get(li)
        if st is None:
            raise KeyError(f"Full-attention layer {li} not configured.")

        if type(offset) is not int or offset < 0:
            raise ValueError(f"offset must be a non-negative int, got {offset!r}")
        min_off = st.n_blocks * st.compress_ratio
        if offset < min_off:
            raise ValueError(
                f"Layer {li} offset ({offset}) < archived cold tokens ({st.n_blocks} * {st.compress_ratio} = {min_off})"
            )
        expected_rem = offset - min_off
        if expected_rem >= st.compress_ratio:
            raise ValueError(
                f"Layer {li} offset ({offset}) exceeds archived cold tokens ({min_off}) by {expected_rem} "
                f">= compress_ratio ({st.compress_ratio}); archive complete blocks before setting hot state."
            )

        if (hot_k is None) != (hot_v is None):
            raise ValueError(f"Layer {li}: hot_k and hot_v must both be provided or both be None.")
        if (kv_tail_k is None) != (kv_tail_v is None):
            raise ValueError(f"Layer {li}: kv_tail_k and kv_tail_v must both be provided or both be None.")
        if (dec_k is None) != (dec_v is None):
            raise ValueError(f"Layer {li}: dec_k and dec_v must both be provided or both be None.")
        if expected_rem > 0:
            if kv_tail_k is None or kv_tail_v is None or idx_tail is None:
                raise ValueError(
                    f"Layer {li} has {expected_rem} unaligned tail tokens (offset={offset}, "
                    f"n_blocks={st.n_blocks}, compress_ratio={st.compress_ratio}); "
                    "kv_tail_k, kv_tail_v, and idx_tail must all be provided."
                )
        elif kv_tail_k is not None or kv_tail_v is not None or idx_tail is not None:
            raise ValueError(
                f"Layer {li} offset={offset} is aligned to archived cold blocks ({min_off}); "
                "kv_tail_k, kv_tail_v, and idx_tail must be None."
            )

        hot_arrays: dict[str, tuple[np.ndarray, Optional[str]]] = {}
        hot_len = 0
        if hot_k is not None and hot_v is not None:
            hk_np, hk_dt = _to_lossless_np(hot_k)
            hv_np, hv_dt = _to_lossless_np(hot_v)
            if hk_np.ndim == 3:
                hk_np = hk_np[None, ...]
            if hv_np.ndim == 3:
                hv_np = hv_np[None, ...]
            if hk_np.ndim != 4 or hv_np.ndim != 4 or hk_np.shape != hv_np.shape:
                raise ValueError(f"Layer {li}: hot_k/hot_v must have matching 4D shape (1, G, W, D), got {hk_np.shape}, {hv_np.shape}")
            if hk_np.shape[0] != 1 or hk_np.shape[1] != st.n_kv_heads or hk_np.shape[3] != st.head_dim:
                raise ValueError(
                    f"Layer {li}: hot_k shape {hk_np.shape} incompatible with (1, {st.n_kv_heads}, <= {st.hot_window}, {st.head_dim})"
                )
            hot_len = int(hk_np.shape[2])
            if hot_len > st.hot_window:
                raise ValueError(f"Layer {li}: hot_k length {hot_len} exceeds hot_window={st.hot_window}")
            hot_arrays["hot_k"] = (hk_np, hk_dt)
            hot_arrays["hot_v"] = (hv_np, hv_dt)

        if kv_tail_k is not None and kv_tail_v is not None:
            tk_np, tk_dt = _to_lossless_np(kv_tail_k)
            tv_np, tv_dt = _to_lossless_np(kv_tail_v)
            if tk_np.ndim == 3:
                tk_np = tk_np[None, ...]
            if tv_np.ndim == 3:
                tv_np = tv_np[None, ...]
            if tk_np.ndim != 4 or tv_np.ndim != 4 or tk_np.shape != tv_np.shape:
                raise ValueError(f"Layer {li}: kv_tail_k/v shape mismatch: {tk_np.shape}, {tv_np.shape}")
            if tk_np.shape[0] != 1 or tk_np.shape[1] != st.n_kv_heads or tk_np.shape[3] != st.head_dim:
                raise ValueError(f"Layer {li}: kv_tail shape {tk_np.shape} incompatible with layer geometry")
            if tk_np.shape[2] != expected_rem:
                raise ValueError(
                    f"Layer {li}: kv_tail length {tk_np.shape[2]} != expected unaligned tail {expected_rem}"
                )
            hot_arrays["kv_tail_k"] = (tk_np, tk_dt)
            hot_arrays["kv_tail_v"] = (tv_np, tv_dt)

        if idx_tail is not None:
            it_np, it_dt = _to_lossless_np(idx_tail)
            if it_np.ndim == 2:
                it_np = it_np[None, ...]
            if it_np.ndim != 3 or it_np.shape[0] != 1 or it_np.shape[2] != st.idx_dim:
                raise ValueError(f"Layer {li}: idx_tail shape {it_np.shape} incompatible with (1, {expected_rem}, {st.idx_dim})")
            if it_np.shape[1] != expected_rem:
                raise ValueError(
                    f"Layer {li}: idx_tail length {it_np.shape[1]} != expected unaligned tail {expected_rem}"
                )
            hot_arrays["idx_tail"] = (it_np, it_dt)

        dec_len: Optional[int] = None
        if dec_k is not None and dec_v is not None:
            dk_np, dk_dt = _to_lossless_np(dec_k)
            dv_np, dv_dt = _to_lossless_np(dec_v)
            if dk_np.ndim == 3:
                dk_np = dk_np[None, ...]
            if dv_np.ndim == 3:
                dv_np = dv_np[None, ...]
            if dk_np.ndim != 4 or dv_np.ndim != 4 or dk_np.shape != dv_np.shape:
                raise ValueError(f"Layer {li}: dec_k/v shape mismatch: {dk_np.shape}, {dv_np.shape}")
            if dk_np.shape[0] != 1 or dk_np.shape[1] != st.n_kv_heads or dk_np.shape[3] != st.head_dim:
                raise ValueError(
                    f"Layer {li}: dec_k shape {dk_np.shape} incompatible with (1, {st.n_kv_heads}, N, {st.head_dim})"
                )
            dec_len = int(dk_np.shape[2])
            hot_arrays["_dec_k"] = (dk_np, dk_dt)
            hot_arrays["_dec_v"] = (dv_np, dv_dt)

        if type(dec_max_pos) is not int or dec_max_pos < -1:
            raise ValueError(f"Layer {li}: dec_max_pos must be an int >= -1, got {dec_max_pos!r}")
        if dec_max_pos >= offset:
            raise ValueError(
                f"Layer {li}: dec_max_pos ({dec_max_pos}) must be < offset ({offset}) so resumed decode "
                "does not omit newly generated tokens."
            )

        if dec_pos is not None:
            if dec_len is None:
                raise ValueError(f"Layer {li}: dec_pos provided without dec_k/dec_v.")
            if _is_torch_tensor(dec_pos):
                dp_raw_arr = np.asarray(dec_pos.detach().cpu().numpy())
            else:
                dp_raw_arr = np.asarray(dec_pos)
            # Validate integer dtype and original bounds BEFORE narrowing to int32 (reject floats/bools/overflow).
            if dp_raw_arr.dtype == np.bool_ or not np.issubdtype(dp_raw_arr.dtype, np.integer):
                raise ValueError(
                    f"Layer {li}: dec_pos must have integer dtype (no floats or bools), got {dp_raw_arr.dtype}"
                )
            if dp_raw_arr.ndim != 1 or int(dp_raw_arr.shape[0]) != dec_len:
                raise ValueError(
                    f"Layer {li}: dec_pos must be 1D integer array of length {dec_len} matching dec_k/v, "
                    f"got shape {dp_raw_arr.shape}"
                )
            if dp_raw_arr.size > 0:
                pmin = int(dp_raw_arr.min())
                pmax = int(dp_raw_arr.max())
                if pmin < 0 or pmax >= offset:
                    raise ValueError(
                        f"Layer {li}: dec_pos entries must lie in [0, {offset}), got [{pmin}, {pmax}]"
                    )
                if dec_max_pos < pmax:
                    raise ValueError(
                        f"Layer {li}: dec_max_pos ({dec_max_pos}) < max(dec_pos) ({pmax})."
                    )
            dp_np = np.array(dp_raw_arr, dtype=np.int32, copy=True, order="C")
            hot_arrays["_dec_pos"] = (dp_np, None)

        st.offset = offset
        st.hot_start = (offset - hot_len) if hot_start is None else int(hot_start)
        st.dec_max_pos = dec_max_pos
        st.dec_age = int(dec_age)
        st.hot_arrays = hot_arrays

    def write_full_attn_layer_from_kv(
        self,
        layer_idx: int,
        k_all: Any,
        v_all: Any,
        block_keys: Any,
        *,
        idx_tail: Any = None,
        archive_chunk_tokens: int = 4096,
    ) -> int:
        """One-shot convenience helper mirroring ``prefill_qwen4_layerwise_l4()`` archiving semantics.

        Splits ``k_all, v_all`` (shape ``(1, G, T, D)`` or ``(G, T, D)``) and
        ``block_keys`` (shape ``(1, T // r, Di)`` or ``(T // r, Di)``) into:
          - ``n_blks = T // r`` streamed cold blocks (in bounded ``archive_chunk_tokens`` slices),
          - optional sub-block tails (``T % r`` tokens) in ``kv_tail_k/v`` and ``idx_tail``,
          - overlapping ``hot_k/v`` covering ``[max(0, T - hot_window), T)``.
        """
        self._require_open()
        li = self._validate_layer_idx(layer_idx)
        st = self._full_layers.get(li)
        if st is None:
            raise KeyError(f"Full-attention layer {li} not configured.")
        if st.n_blocks != 0:
            raise ValueError(f"Layer {li} already has {st.n_blocks} blocks; write_full_attn_layer_from_kv expects empty layer.")
        if archive_chunk_tokens <= 0:
            raise ValueError(f"archive_chunk_tokens must be >= 1, got {archive_chunk_tokens}")

        # Inspect shapes on the input device/buffer first (zero full-context host copy!)
        k_shape = _raw_array_shape(k_all)
        v_shape = _raw_array_shape(v_all)
        if len(k_shape) == 4:
            if k_shape[0] != 1:
                raise ValueError(f"Layer {li}: expected batch size 1 for 4D k_all, got {k_shape}")
            k_time_axis = 2
            k_g, T, k_d = k_shape[1], k_shape[2], k_shape[3]
        elif len(k_shape) == 3:
            k_time_axis = 1
            k_g, T, k_d = k_shape[0], k_shape[1], k_shape[2]
        else:
            raise ValueError(f"Layer {li}: k_all must be 3D (G, T, D) or 4D (1, G, T, D), got {k_shape}")

        if len(v_shape) == 4:
            if v_shape[0] != 1:
                raise ValueError(f"Layer {li}: expected batch size 1 for 4D v_all, got {v_shape}")
            v_time_axis = 2
            v_g, v_T, v_d = v_shape[1], v_shape[2], v_shape[3]
        elif len(v_shape) == 3:
            v_time_axis = 1
            v_g, v_T, v_d = v_shape[0], v_shape[1], v_shape[2]
        else:
            raise ValueError(f"Layer {li}: v_all must be 3D (G, T, D) or 4D (1, G, T, D), got {v_shape}")

        if (k_g, T, k_d) != (v_g, v_T, v_d) or k_g != st.n_kv_heads or k_d != st.head_dim:
            raise ValueError(
                f"Layer {li}: k_all {k_shape} / v_all {v_shape} incompatible with (G={st.n_kv_heads}, T, D={st.head_dim})"
            )

        r = st.compress_ratio
        n_blks = T // r
        n_fl = n_blks * r
        rem = T - n_fl

        bk_shape = _raw_array_shape(block_keys)
        if len(bk_shape) == 3:
            if bk_shape[0] != 1:
                raise ValueError(f"Layer {li}: expected batch size 1 for 3D block_keys, got {bk_shape}")
            bk_axis = 1
            bk_n, bk_di = bk_shape[1], bk_shape[2]
        elif len(bk_shape) == 2:
            bk_axis = 0
            bk_n, bk_di = bk_shape[0], bk_shape[1]
        else:
            raise ValueError(f"Layer {li}: block_keys must be 2D or 3D, got {bk_shape}")
        if (bk_n, bk_di) != (n_blks, st.idx_dim):
            raise ValueError(
                f"Layer {li}: block_keys must have shape ({n_blks}, {st.idx_dim}) for T={T}, r={r}, got {bk_shape}"
            )

        # Validate unaligned tail contract BEFORE writing any cold blocks to disk
        if rem > 0:
            if idx_tail is None:
                raise ValueError(
                    f"Layer {li}: T={T} is not divisible by compress_ratio={r} (rem={rem}); "
                    "idx_tail with length rem must be provided to preserve QSAIndexer alignment."
                )
            it_shape = _raw_array_shape(idx_tail)
            if len(it_shape) == 3:
                if it_shape[0] != 1 or it_shape[1] != rem or it_shape[2] != st.idx_dim:
                    raise ValueError(f"Layer {li}: idx_tail shape {it_shape} incompatible with (1, {rem}, {st.idx_dim})")
            elif len(it_shape) == 2:
                if it_shape[0] != rem or it_shape[1] != st.idx_dim:
                    raise ValueError(f"Layer {li}: idx_tail shape {it_shape} incompatible with ({rem}, {st.idx_dim})")
            else:
                raise ValueError(f"Layer {li}: idx_tail must be 2D or 3D, got {it_shape}")
        elif idx_tail is not None:
            raise ValueError(f"Layer {li}: idx_tail provided when T={T} is already aligned to r={r}")

        if n_blks > 0:
            blk_step = max(1, archive_chunk_tokens // r)
            for b0 in range(0, n_blks, blk_step):
                b1 = min(b0 + blk_step, n_blks)
                t0, t1 = b0 * r, b1 * r
                self.append_cold_blocks(
                    li,
                    _slice_axis_preserving_tag(k_all, k_time_axis, t0, t1),
                    _slice_axis_preserving_tag(v_all, v_time_axis, t0, t1),
                    _slice_axis_preserving_tag(block_keys, bk_axis, b0, b1),
                )

        kv_tail_k_arg = _slice_axis_preserving_tag(k_all, k_time_axis, n_fl, T) if rem > 0 else None
        kv_tail_v_arg = _slice_axis_preserving_tag(v_all, v_time_axis, n_fl, T) if rem > 0 else None

        hot_start = max(0, T - st.hot_window)
        hot_k_arg = _slice_axis_preserving_tag(k_all, k_time_axis, hot_start, T) if T > 0 else None
        hot_v_arg = _slice_axis_preserving_tag(v_all, v_time_axis, hot_start, T) if T > 0 else None

        self.set_full_attn_hot_state(
            li,
            offset=T,
            hot_start=hot_start,
            hot_k=hot_k_arg,
            hot_v=hot_v_arg,
            kv_tail_k=kv_tail_k_arg,
            kv_tail_v=kv_tail_v_arg,
            idx_tail=idx_tail,
        )
        return n_blks

    def finalize(self) -> Path:
        """Flush and fsync all cold files, write ``state.npz`` and ``meta.json`` atomically."""
        self._require_open()
        if not self._full_layers:
            raise ValueError("Refusing to finalize Qwen4 session with no full-attention layers.")

        # Validate offset uniformity and tail invariants across all full-attention layers BEFORE committing
        full_ordered = [self._full_layers[li] for li in sorted(self._full_layers)]
        offsets: set[int] = set()
        for st in full_ordered:
            eff_off = (st.n_blocks * st.compress_ratio) if st.offset is None else st.offset
            rem = eff_off - st.n_blocks * st.compress_ratio
            if rem < 0 or rem >= st.compress_ratio:
                raise ValueError(
                    f"Layer {st.layer_idx}: offset ({eff_off}) is inconsistent with archived cold blocks "
                    f"({st.n_blocks} * {st.compress_ratio})."
                )
            has_tk = "kv_tail_k" in st.hot_arrays
            has_tv = "kv_tail_v" in st.hot_arrays
            has_it = "idx_tail" in st.hot_arrays
            if rem > 0:
                if not (has_tk and has_tv and has_it):
                    raise ValueError(
                        f"Layer {st.layer_idx}: unaligned offset={eff_off} (rem={rem}) requires "
                        "kv_tail_k, kv_tail_v, and idx_tail of length rem."
                    )
                tk_len = int(st.hot_arrays["kv_tail_k"][0].shape[2])
                tv_len = int(st.hot_arrays["kv_tail_v"][0].shape[2])
                it_len = int(st.hot_arrays["idx_tail"][0].shape[1])
                if not (tk_len == tv_len == it_len == rem):
                    raise ValueError(
                        f"Layer {st.layer_idx}: tail lengths (kv_k={tk_len}, kv_v={tv_len}, idx={it_len}) "
                        f"!= expected rem={rem}."
                    )
            elif has_tk or has_tv or has_it:
                raise ValueError(
                    f"Layer {st.layer_idx}: aligned offset={eff_off} must not carry partial tails."
                )
            st.offset = eff_off
            offsets.add(eff_off)
        if len(offsets) > 1:
            raise ValueError(
                f"Refusing to finalize Qwen4 session with skewed full-attention layer offsets: {sorted(offsets)}"
            )

        n_full = len(full_ordered)
        full_ordinal = {st.layer_idx: j for j, st in enumerate(full_ordered)}
        keep_rel_paths: list[str] = []
        arrays: dict[str, np.ndarray] = {}
        layers_meta: list[dict[str, Any]] = []
        full_attn_specs: list[dict[str, Any]] = []
        committed = False

        try:
            # 1. Flush, fsync, close, and atomically rename all cold layer files
            for st in full_ordered:
                for fd_attr, tmp_p, dst_p in (
                    ("kv_fd", st.kv_tmp, st.kv_path),
                    ("idx_fd", st.idx_tmp, st.idx_path),
                    ("sbox_fd", st.sbox_tmp, st.sbox_path),
                ):
                    fd = getattr(st, fd_attr)
                    if fd >= 0:
                        try:
                            os.fsync(fd)
                        finally:
                            os.close(fd)
                            setattr(st, fd_attr, -1)
                    os.replace(str(tmp_p), str(dst_p))
                    self._created_dst_files.append(dst_p)
                keep_rel_paths.extend(
                    [f"{st.rel_disk_prefix}.kv", f"{st.rel_disk_prefix}.idx", f"{st.rel_disk_prefix}.sbox"]
                )

            # 2. Assemble state.npz arrays and per-layer metadata
            for li in range(self.num_layers):
                if li in self._full_layers:
                    st = self._full_layers[li]
                    j = full_ordinal[li]
                    eff_flush = j if st.flush_phase is None else int(st.flush_phase)
                    eff_refresh = (
                        (eff_flush * st.refresh_interval) // max(1, n_full)
                        if st.refresh_phase is None
                        else int(st.refresh_phase)
                    )
                    meta_l: dict[str, Any] = {
                        "type": "hkv_full_attn",
                        "layer_idx": li,
                        "offset": int(st.offset if st.offset is not None else 0),
                        "n_blocks": int(st.n_blocks),
                        "n_sboxes": int(st.n_sboxes),
                        "sbox_size": int(st.sbox_size),
                        "sbox_tail_n": int(st.sbox_tail_n),
                        "hot_start": int(st.hot_start),
                        "n_kv_heads": int(st.n_kv_heads),
                        "head_dim": int(st.head_dim),
                        "idx_dim": int(st.idx_dim),
                        "compress_ratio": int(st.compress_ratio),
                        "hot_window": int(st.hot_window),
                        "refresh_interval": int(st.refresh_interval),
                        "refresh_phase": eff_refresh,
                        "flush_phase": eff_flush,
                        "async_prefetch": bool(st.async_prefetch),
                        "dtype": st.dtype,
                        "dec_max_pos": int(st.dec_max_pos),
                        "dec_age": int(st.dec_age),
                        "rel_disk_prefix": st.rel_disk_prefix,
                    }
                    if st.layer_cipher is not None:
                        meta_l["crypto_state"] = st.layer_cipher.export_state()
                    full_attn_specs.append(
                        {
                            "layer_idx": li,
                            "n_kv_heads": int(st.n_kv_heads),
                            "head_dim": int(st.head_dim),
                            "idx_dim": int(st.idx_dim),
                            "r": int(st.compress_ratio),
                        }
                    )
                    if st.sbox_tail_n > 0:
                        arrays[f"L{li:02d}_sbox_tail"] = st.sbox_tail[: st.sbox_tail_n].copy()
                    if "_dec_pos" in st.hot_arrays:
                        dp_np, _ = st.hot_arrays["_dec_pos"]
                        arrays[f"L{li:02d}__dec_pos"] = dp_np
                        meta_l["has__dec_pos"] = True
                    for attr in ("hot_k", "hot_v", "kv_tail_k", "kv_tail_v", "idx_tail", "_dec_k", "_dec_v"):
                        if attr in st.hot_arrays:
                            arr_np, dt_s = st.hot_arrays[attr]
                            arrays[f"L{li:02d}_{attr}"] = arr_np
                            meta_l[f"has_{attr}"] = True
                            meta_l[f"dtype_{attr}"] = dt_s or st.dtype
                    layers_meta.append(meta_l)
                elif li in self._linear_layers:
                    n_slots, slots_map = self._linear_layers[li]
                    meta_l = {"type": "linear_arrays", "layer_idx": li, "n_slots": int(n_slots)}
                    for si, (arr_np, dt_s) in sorted(slots_map.items()):
                        arrays[f"L{li:02d}_s{si}"] = arr_np
                        meta_l[f"slot_{si}_dtype"] = dt_s
                    layers_meta.append(meta_l)
                else:
                    layers_meta.append({"type": "other", "layer_idx": li})

            # 3. Write state.npz (or state.npz.enc) atomically
            state_save_id: Optional[str] = None
            state_sha256: Optional[str] = None
            if self._cipher is not None:
                state_file = f"{self._gen_rel}/state.npz.enc" if self._gen_rel else "state.npz.enc"
                buf = io.BytesIO()
                np.savez(buf, **arrays)
                state_save_id = os.urandom(16).hex()
                enc_blob = self._cipher.encrypt_blob(
                    "state_npz", buf.getvalue(), context=state_save_id.encode("ascii")
                )
                state_sha256 = hashlib.sha256(enc_blob).hexdigest()
                state_dst = self.session_dir / state_file
                tmp_npz = state_dst.with_name(f".state.tmp_{uuid.uuid4().hex[:8]}.npz.enc")
                try:
                    fd_s = os.open(str(tmp_npz), os.O_CREAT | os.O_WRONLY | os.O_TRUNC | _O_BIN, 0o600)
                    try:
                        _write_all_fd(fd_s, enc_blob)
                        os.fsync(fd_s)
                    finally:
                        os.close(fd_s)
                    os.replace(str(tmp_npz), str(state_dst))
                    self._created_dst_files.append(state_dst)
                except Exception:
                    tmp_npz.unlink(missing_ok=True)
                    raise
            else:
                state_file = f"{self._gen_rel}/state.npz" if self._gen_rel else "state.npz"
                state_dst = self.session_dir / state_file
                tmp_npz = state_dst.with_name(f".state.tmp_{uuid.uuid4().hex[:8]}.npz")
                try:
                    with open(tmp_npz, "wb") as f:
                        np.savez(f, **arrays)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(str(tmp_npz), str(state_dst))
                    self._created_dst_files.append(state_dst)
                except Exception:
                    tmp_npz.unlink(missing_ok=True)
                    raise

            if self._gen_rel:
                _fsync_dir(self._target_dir)

            # 4. Write meta.json atomically (signing manifest when encrypted)
            payload: dict[str, Any] = {
                "version": 2,
                "format": "horizonkv_qwen4_session",
                "model_id": self.model_id,
                "state_file": state_file,
                "fingerprint": {
                    "num_layers": self.num_layers,
                    "full_attn_layers": full_attn_specs,
                },
                "layers": layers_meta,
            }
            if self._norm_fp is not None:
                payload["model_fingerprint"] = self._norm_fp
                payload["model_hash"] = self._norm_fp["sha256"]
            if state_save_id is not None:
                payload["state_save_id"] = state_save_id
            if state_sha256 is not None:
                payload["state_sha256"] = state_sha256
            if self._cipher is not None:
                enc_meta = self._cipher.make_metadata()
                payload["encryption"] = enc_meta
                enc_meta["manifest_mac_hex"] = self._cipher.sign_manifest(
                    _canonical_qwen4_manifest_bytes(payload)
                )

            # 4. Serialize meta.json commit and superseded-generation reclamation under a session writer lock
            # so overlapping finalizers can never delete a newer committed generation.
            with SessionWriterLock(self.session_dir):
                prev_root_files: list[str] = []
                meta_path = self.session_dir / "meta.json"
                if meta_path.exists():
                    try:
                        prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                        if isinstance(prev_meta, dict):
                            sf = prev_meta.get("state_file")
                            if isinstance(sf, str) and sf and not sf.startswith("gen_"):
                                prev_root_files.append(sf)
                            for plm in prev_meta.get("layers", []):
                                if isinstance(plm, dict):
                                    rp = plm.get("rel_disk_prefix")
                                    if isinstance(rp, str) and rp and not rp.startswith("gen_"):
                                        prev_root_files.extend([f"{rp}.kv", f"{rp}.idx", f"{rp}.sbox"])
                    except Exception:
                        prev_root_files = []

                tmp_meta = self.session_dir / f".meta.tmp_{uuid.uuid4().hex[:8]}.json"
                try:
                    with open(tmp_meta, "w", encoding="utf-8") as f:
                        json.dump(payload, f, indent=2)
                        f.flush()
                        os.fsync(f.fileno())
                    os.replace(str(tmp_meta), str(meta_path))
                except Exception:
                    tmp_meta.unlink(missing_ok=True)
                    raise

                committed = True
                # Mark finalized immediately upon atomic meta.json commit so post-commit cleanup
                # errors can never trigger abort() and delete the committed generation.
                self._finalized = True
                _fsync_dir(self.session_dir)
                keep_rel_paths.append(state_file)
                try:
                    reclaim_superseded_generations(
                        self.session_dir,
                        active_gen=self._gen_rel,
                        prev_root_files=prev_root_files,
                        keep_rel_paths=keep_rel_paths,
                    )
                finally:
                    self.close()
            return self.session_dir
        except Exception:
            if not committed:
                self.abort()
            raise

    def abort(self) -> None:
        """Close all open descriptors and remove uncommitted staging files/generations."""
        if self._finalized:
            self.close()
            return
        self._close_fds()
        if self._gen_rel:
            shutil.rmtree(self._target_dir, ignore_errors=True)
        else:
            for p in self._created_tmp_files:
                p.unlink(missing_ok=True)
            for p in self._created_dst_files:
                p.unlink(missing_ok=True)
        self._created_tmp_files.clear()
        self._created_dst_files.clear()
        self.close()

    def _close_fds(self) -> None:
        for st in self._full_layers.values():
            for attr in ("kv_fd", "idx_fd", "sbox_fd"):
                fd = getattr(st, attr)
                if fd >= 0:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    setattr(st, attr, -1)

    def close(self) -> None:
        """Release open file descriptors, staging pin, and wipe in-memory cipher material."""
        if self._closed:
            return
        self._close_fds()
        if self._gen_pin is not None:
            self._gen_pin.release()
            self._gen_pin = None
        if self._cipher is not None:
            self._cipher.release()
            self._cipher = None
        self._closed = True
