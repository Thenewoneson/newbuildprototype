"""L4 Tomography-Filtered Int8 Virtual Attention Archive for PALIMPSEST-LM / HorizonKV.

Provides an O(1)-GPU-VRAM cold KV archive backed by either contiguous Host RAM (`disk_dir=None`)
or NVMe Direct-I/O (`disk_dir=Path(...)`, `F_NOCACHE` on macOS and page-aligned
`fdatasync` + `POSIX_FADV_DONTNEED` on Linux):
  - Enabled on tomography-selected retrieval KV groups (0 bytes on skipped local groups).
  - Receives ONLY tokens strictly evicted/rejected from L2 (or directly from L1 when L2=0),
    maintaining strict disjointness across L0, L1_hot, L1_med, L2_ep, L2_hh, and L4.
  - Storage complexity:
      * GPU VRAM: strictly O(1) (0 permanent cold-archive bytes on GPU).
      * NVMe disk (`disk_dir` set): O(T) (`(2*D + 8) B/tok` in `.blk` + `(2*D + 4)/B B/tok`
        in `.box` for block size `B`).
      * Host RAM (`disk_dir` set): O(1) (`< B` staging tail) on strictly chronological streams;
        `8 B/tok` O(T) compact `(pos, row)` position index on unordered L2-eviction streams.
  - Block upper bound (following Quest, Tang et al., ICML 2024; ArkVale, Chen et al., NeurIPS 2024):
        UB(q, b) = b_scale * (max(q, 0) @ b_max[b] + min(q, 0) @ b_min[b])
                   + c_D * ||q||_2 * ||max(|b_min[b]|, |b_max[b]|)||_2 * b_scale
    evaluated in float32 with IEEE-754 outward-rounded fp16 scales, int8 bounds, and Higham's
    Cauchy-Schwarz float32 rounding margin `c_D = (D + 4) * 2^-22`, yielding a strictly sound
    upper bound on `fl(q · k_t)` for optional certified branch-and-bound top-k verification.
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import errno
import math
import os
import sys
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

try:
    import resource
except ImportError:  # Windows
    resource = None  # type: ignore[assignment]

try:
    import mlx.core as mx
except ImportError:  # Non-Apple-Silicon / Windows / Linux CPU+CUDA hosts
    mx = None  # type: ignore[assignment]

import numpy as np

_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_O_BINARY = getattr(os, "O_BINARY", 0)
_IS_DARWIN = sys.platform == "darwin"
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_PAGE_SIZE = max(4096, int(os.sysconf("SC_PAGE_SIZE"))) if hasattr(os, "sysconf") else 4096
_NOFILE_BUMPED = False
_NVME_POOL: Optional[concurrent.futures.ThreadPoolExecutor] = None
_FP16_MIN_POS = np.nextafter(np.float16(0.0), np.float16(1.0))  # 2^-24, exact normal float32
_WIN_WRITE_FD_LOCK = threading.Lock()
_WIN_WRITE_FD_CACHE: dict[int, tuple[str, int]] = {}


def _close_win_write_cache(fd: int) -> None:
    """Close and evict any Windows cached write handle associated with `fd`."""
    if fd < 0:
        return
    with _WIN_WRITE_FD_LOCK:
        cached = _WIN_WRITE_FD_CACHE.pop(fd, None)
    if cached is not None:
        try:
            os.close(cached[1])
        except OSError:
            pass


def _get_nvme_pool() -> concurrent.futures.ThreadPoolExecutor:
    global _NVME_POOL
    if _NVME_POOL is None:
        _NVME_POOL = concurrent.futures.ThreadPoolExecutor(
            max_workers=16, thread_name_prefix="hkv-l4-nvme"
        )
    return _NVME_POOL


def _ensure_nofile_limit(min_limit: int = 4096) -> None:
    global _NOFILE_BUMPED
    if _NOFILE_BUMPED:
        return
    if resource is not None:
        try:
            soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
            target = min(max(soft, min_limit), hard if hard != resource.RLIM_INFINITY else min_limit)
            if target > soft:
                resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        except Exception:
            pass
    _NOFILE_BUMPED = True


def _enable_nocache(fd: int) -> None:
    if _IS_DARWIN and fcntl is not None:
        try:
            fcntl.fcntl(fd, _F_NOCACHE, 1)
        except Exception:
            pass


class _FDSlot:
    """Pooled lazy file-descriptor slot for one GroupL4Archive file."""

    __slots__ = ("key", "path", "readonly", "dev_ino", "fd", "in_use", "closed")

    def __init__(
        self,
        key: int,
        path: Path,
        *,
        readonly: bool,
        dev_ino: tuple[int, int],
        fd: int,
    ) -> None:
        self.key = key
        self.path = path
        self.readonly = bool(readonly)
        self.dev_ino = dev_ino
        self.fd = fd
        self.in_use = 0
        self.closed = False


class _L4FDPool:
    """Process-wide thread-safe bounded LRU file-descriptor pool for GroupL4Archive.

    Prevents `Errno 24 (EMFILE)` on full-coverage multi-group models (e.g. Phi-3.5
    32 layers x 32 KV groups = 2,048-6,144 logical files across live/reopened/delta
    archives) by keeping at most `HKV_L4_MAX_OPEN_FDS` (default 256) OS descriptors
    open at once. Never evicts an FD whose `(st_dev, st_ino)` no longer matches `path`
    on disk (preserving open-reader safety if an external caller unlinks or replaces a
    raw path in-place).
    """

    def __init__(self, max_open: Optional[int] = None) -> None:
        self._lock = threading.RLock()
        self._next_key = 1
        self._open: collections.OrderedDict[int, _FDSlot] = collections.OrderedDict()
        self._fd_paths: dict[int, str] = {}
        env_cap = os.environ.get("HKV_L4_MAX_OPEN_FDS")
        if max_open is not None:
            self._max_open = max(32, int(max_open))
        elif env_cap:
            try:
                self._max_open = max(32, int(env_cap))
            except ValueError:
                self._max_open = 256
        else:
            self._max_open = 256

    @property
    def max_open(self) -> int:
        return self._max_open

    def open_count(self) -> int:
        with self._lock:
            return len(self._open)

    def path_for_fd(self, fd: int) -> Optional[str]:
        with self._lock:
            return self._fd_paths.get(fd)

    def _evict_to_fit(self, limit: int) -> None:
        """Caller must hold `self._lock`."""
        if len(self._open) <= limit:
            return
        for key, slot in list(self._open.items()):
            if len(self._open) <= limit:
                break
            if slot.in_use > 0 or slot.fd < 0:
                continue
            try:
                cur_st = os.stat(str(slot.path))
                if (cur_st.st_dev, cur_st.st_ino) != slot.dev_ino:
                    continue
            except OSError:
                continue
            fd = slot.fd
            slot.fd = -1
            del self._open[key]
            self._fd_paths.pop(fd, None)
            _close_win_write_cache(fd)
            if not slot.readonly:
                _drop_page_cache(fd, 0, 0, sync=True)
            try:
                os.close(fd)
            except OSError:
                pass

    def _raw_open_with_retry(self, path: Path, flags: int, mode: Optional[int] = None) -> int:
        """Caller must hold `self._lock`."""
        self._evict_to_fit(max(0, self._max_open - 1))
        open_flags = flags | _O_BINARY
        try:
            fd = os.open(str(path), open_flags) if mode is None else os.open(str(path), open_flags, mode)
        except OSError as exc:
            if exc.errno != errno.EMFILE:
                raise
            # Emergency eviction of all idle evictable FDs before retrying once
            self._evict_to_fit(0)
            fd = os.open(str(path), open_flags) if mode is None else os.open(str(path), open_flags, mode)
        _enable_nocache(fd)
        self._fd_paths[fd] = str(path)
        return fd

    def register(
        self,
        path: Path,
        *,
        flags: int,
        readonly: bool,
        mode: Optional[int] = None,
    ) -> _FDSlot:
        with self._lock:
            fd = self._raw_open_with_retry(path, flags, mode=mode)
            try:
                st = os.fstat(fd)
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            key = self._next_key
            self._next_key += 1
            slot = _FDSlot(key, path, readonly=readonly, dev_ino=(st.st_dev, st.st_ino), fd=fd)
            self._open[key] = slot
            self._evict_to_fit(self._max_open)
            return slot

    def ensure_open(self, slot: Optional[_FDSlot]) -> int:
        if slot is None:
            return -1
        with self._lock:
            if slot.closed:
                return -1
            if slot.fd >= 0:
                if slot.key in self._open:
                    self._open.move_to_end(slot.key)
                return slot.fd
            flags = os.O_RDONLY if slot.readonly else os.O_RDWR
            fd = self._raw_open_with_retry(slot.path, flags)
            try:
                st = os.fstat(fd)
                if (st.st_dev, st.st_ino) != slot.dev_ino:
                    os.close(fd)
                    raise OSError(
                        f"Underlying file inode changed unexpectedly while reopening {slot.path}"
                    )
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                raise
            slot.fd = fd
            self._open[slot.key] = slot
            self._evict_to_fit(self._max_open)
            return fd

    @contextlib.contextmanager
    def lease(self, slot: _FDSlot) -> Iterator[int]:
        with self._lock:
            if slot.closed:
                raise ValueError(f"Attempted I/O on closed L4 archive file: {slot.path}")
            if slot.fd < 0:
                flags = os.O_RDONLY if slot.readonly else os.O_RDWR
                fd = self._raw_open_with_retry(slot.path, flags)
                try:
                    st = os.fstat(fd)
                    if (st.st_dev, st.st_ino) != slot.dev_ino:
                        os.close(fd)
                        raise OSError(
                            f"Underlying file inode changed unexpectedly while reopening {slot.path}"
                        )
                except Exception:
                    try:
                        os.close(fd)
                    except OSError:
                        pass
                    raise
                slot.fd = fd
                self._open[slot.key] = slot
            else:
                if slot.key in self._open:
                    self._open.move_to_end(slot.key)
            slot.in_use += 1
            leased_fd = slot.fd
        try:
            yield leased_fd
        finally:
            with self._lock:
                slot.in_use = max(0, slot.in_use - 1)
                if len(self._open) > self._max_open:
                    self._evict_to_fit(self._max_open)

    def retire(self, slot: Optional[_FDSlot]) -> None:
        if slot is None:
            return
        close_fd = -1
        with self._lock:
            slot.closed = True
            self._open.pop(slot.key, None)
            close_fd = slot.fd
            slot.fd = -1
            if close_fd >= 0:
                self._fd_paths.pop(close_fd, None)
        if close_fd >= 0:
            _close_win_write_cache(close_fd)
            try:
                os.close(close_fd)
            except OSError:
                pass


_L4_FD_POOL = _L4FDPool()


def _drop_page_cache(fd: int, offset: int = 0, length: int = 0, *, sync: bool = False) -> None:
    """Evict Linux OS page cache on 4 KiB-aligned boundaries (flushing dirty pages when sync=True)."""
    if (not _IS_DARWIN) and _HAS_FADVISE and fd >= 0:
        try:
            if sync:
                if hasattr(os, "fdatasync"):
                    os.fdatasync(fd)
                else:
                    os.fsync(fd)
            if offset == 0 and length == 0:
                aligned_off, aligned_len = 0, 0
            else:
                pg = _PAGE_SIZE
                aligned_off = (max(0, int(offset)) // pg) * pg
                if length > 0:
                    end = max(0, int(offset)) + int(length)
                    aligned_end = ((end + pg - 1) // pg) * pg
                    aligned_len = aligned_end - aligned_off
                else:
                    aligned_len = 0
            os.posix_fadvise(fd, aligned_off, aligned_len, os.POSIX_FADV_DONTNEED)
        except Exception:
            pass


def _pwrite_all(fd: int, data: bytes | memoryview, offset: int) -> int:
    """Write all bytes at `offset` using a short-write retry loop, with thread-safe Windows fallback."""
    mv = memoryview(data)
    if mv.format != "B":
        mv = mv.cast("B")
    total = len(mv)
    written = 0
    while written < total:
        if hasattr(os, "pwrite"):
            n = os.pwrite(fd, mv[written:], offset + written)
        else:
            # Windows fallback: reuse a cached O_RDWR|O_BINARY write handle strictly under
            # _WIN_WRITE_FD_LOCK across lseek+write (zero concurrent offset or close races).
            path = _L4_FD_POOL.path_for_fd(fd)
            if path is None:
                raise OSError(f"No tracked path for fd {fd} (Windows pwrite emulation)")
            with _WIN_WRITE_FD_LOCK:
                cached = _WIN_WRITE_FD_CACHE.get(fd)
                if cached is not None and cached[0] == path:
                    w_fd = cached[1]
                else:
                    if cached is not None:
                        try:
                            os.close(cached[1])
                        except OSError:
                            pass
                    w_fd = os.open(path, os.O_RDWR | _O_BINARY)
                    _WIN_WRITE_FD_CACHE[fd] = (path, w_fd)
                os.lseek(w_fd, offset + written, os.SEEK_SET)
                n = os.write(w_fd, mv[written:])
        if n <= 0:
            raise OSError(f"Short pwrite at offset {offset + written}")
        written += n
    _drop_page_cache(fd, offset, total, sync=True)
    return total


def _pread_all(fd: int, size: int, offset: int) -> bytes:
    """Read exactly `size` bytes at `offset` (Zig 16-thread pread for >=512 KiB; independent handle on Windows)."""
    if size <= 0:
        return b""
    if hasattr(os, "pread"):
        if size >= 524288:
            try:
                from horizonkv.native import native_pread_parallel

                raw = native_pread_parallel(fd, size, offset, num_threads=16)
                if raw is not None:
                    _drop_page_cache(fd, offset, size)
                    return raw
            except OSError:
                raise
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

    # Windows fallback: open an independent O_RDONLY|O_BINARY handle per positional read so
    # concurrent worker threads never share a file offset.
    path = _L4_FD_POOL.path_for_fd(fd)
    if path is None:
        raise OSError(f"No tracked path for fd {fd} (Windows pread emulation)")
    r_fd = os.open(path, os.O_RDONLY | _O_BINARY)
    try:
        os.lseek(r_fd, offset, os.SEEK_SET)
        chunks = []
        got = 0
        while got < size:
            chunk = os.read(r_fd, size - got)
            if not chunk:
                raise EOFError(f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})")
            chunks.append(chunk)
            got += len(chunk)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)
    finally:
        os.close(r_fd)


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
    xmin = x.min(axis=1)  # (nb, D) float32
    xmax = x.max(axis=1)  # (nb, D) float32
    amax = np.maximum(np.abs(xmin), np.abs(xmax)).max(axis=1)  # (nb,) float32
    bscale = _fp16_scale_ceil(amax)  # (nb,) float16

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
    k_b: np.ndarray,    # (nb, B, D) int8
    ks_b: np.ndarray,   # (nb, B) float16
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute outward-rounded exact `[bmin, bmax, bscale]` guaranteeing `bmin*s <= xmin` & `bmax*s >= xmax`."""
    x = k_b.astype(np.float32) * ks_b.astype(np.float32)[:, :, None]  # (nb, B, D) exact in float32
    return _compute_sound_box_bounds_f32(x)


def _quant_int8_rows_np(x_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    amax = np.abs(x_f32).max(axis=-1, keepdims=True)
    scale = np.clip(amax / 127.0, float(_FP16_MIN_POS), float(np.finfo(np.float16).max)).astype(np.float16)
    q = np.clip(np.round(x_f32 / scale.astype(np.float32)), -127.0, 127.0).astype(np.int8)
    return q, scale.reshape(-1)


def _normalize_cold_quant(cold_quant: str) -> str:
    cq = str(cold_quant).strip().lower()
    if cq not in ("int8", "wht4", "wht3"):
        raise ValueError(f"Unsupported cold_quant={cold_quant!r}; expected 'int8', 'wht4', or 'wht3'.")
    return cq


@dataclass
class L4Config:
    enabled: bool = False
    top_tokens: int = 256           # exact top-K cold tokens paged in per active group on single-token C==1 query
    k_per_query: int = 32           # per-(head, query_tok) exact top-k union on C>1 query prefill (zero starvation!)
    expand_lo: int = -1             # contiguous left neighbor expansion around each top-k hit
    expand_hi: int = 4              # contiguous right neighbor expansion (loads full multi-token value spans at once!)
    page_size: int = 32             # compatibility alias
    top_pages: int = 8              # compatibility alias when top_tokens <= 0
    min_k_ep_for_l4: int = 0        # if > 0, enable L4 only on KV groups with K_ep >= threshold
    top_group_frac: float = 0.25    # if min_k_ep_for_l4 == 0, enable on top frac of KV groups by K_ep
    refresh_interval: int = 32      # reuse paged-in [-1..+4] L4 working set across decode tokens (keeps ~50 tok/s!)
    layer_prefill: bool = False     # if True, use zero-drift Layer-by-Layer Flash-Exact prefill (1/L transient KV)
    disk_dir: Optional[Path] = None # if set, NVMe Direct-I/O (F_NOCACHE) cold store with 0 permanent host RAM!
    box_block_size: int = 16        # tokens per exact min-max bounding box in NVMe mode
    box_top_blocks: int = 48        # candidate boxes per query vector verified via exact NVMe pread
    l4_prefill_guide: bool = False  # if True, sample L4 cold tokens during streaming prefill to prevent long-context drift
    l4_guide_tokens: int = 256      # cold tokens paged per active group during L4-guided streaming prefill
    encrypt_l4: bool = False        # optional hardware AES-256-GCM AEAD encryption + crypto-shredding for NVMe L4
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None
    sector_align: bool = False      # optional 4 KiB sector-aligned NVMe block records for F_NOCACHE/USB4 SSDs
    value_residual: bool = False    # v0.6.0: Zero-Drop Value Moment Residual for pruned cold blocks
    cold_quant: str = "int8"        # v0.7.0: cold NVMe block codec ("int8", "wht4", or "wht3")

    def effective_top_tokens(self) -> int:
        if self.top_tokens > 0:
            return int(self.top_tokens)
        return int(self.page_size) * int(self.top_pages)


class GroupL4Archive:
    """Int8 cold archive for one retrieval KV group (Host RAM or O(1)-GPU / O(T)-NVMe Direct-I/O)."""

    def __init__(
        self,
        d_h: int,
        page_size: int = 32,
        disk_path: Optional[Path] = None,
        box_block_size: int = 16,
        box_top_blocks: int = 48,
        unlink_on_close: bool = True,
        sector_align: bool = False,
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        _session_cipher: Optional[Any] = None,
        _layer_cipher: Optional[Any] = None,
        cipher_layer_id: int = 0,
        _open_existing: bool = False,
        enable_moment_residual: bool = False,
        cold_quant: str = "int8",
    ):
        self.d_h = int(d_h)
        self.page_size = int(page_size)
        self.disk_path = Path(disk_path) if disk_path is not None else None
        self.box_block_size = int(box_block_size)
        self.box_top_blocks = int(box_top_blocks)
        self._unlink_on_close = bool(unlink_on_close)
        self.sector_align = bool(sector_align)
        self.enable_moment_residual: bool = bool(enable_moment_residual)
        self.cold_quant: str = _normalize_cold_quant(cold_quant)
        self._wht_bits: int = 4 if self.cold_quant == "wht4" else (3 if self.cold_quant == "wht3" else 0)
        self._rk_wht: int = 0
        self._wht_mu_k: Optional[np.ndarray] = None
        self._wht_mu_v: Optional[np.ndarray] = None
        self._m_mu_k: Optional[np.ndarray] = None
        self._m_mu_v: Optional[np.ndarray] = None
        self._moment_boxes: Optional[np.ndarray] = None
        self._moment_pos_lo: Optional[np.ndarray] = None
        self._moment_pos_hi: Optional[np.ndarray] = None
        self._moment_n_blocks: int = 0

        self._cap: int = 0
        self.n_tok: int = 0
        self._sorted: bool = True
        self._last_pos: int = -1

        # RAM-mode buffers
        self._k: Optional[np.ndarray] = None    # (cap, D) int8
        self._v: Optional[np.ndarray] = None    # (cap, D) int8
        self._ks: Optional[np.ndarray] = None   # (cap,) float16
        self._vs: Optional[np.ndarray] = None   # (cap,) float16
        self._pos: Optional[np.ndarray] = None  # (cap,) int32

        # Compact chronological position -> archive row index (disk mode ONLY when unordered!)
        # Strictly monotonic chronological streams keep 0 B overhead here.
        self._uo_pos: Optional[np.ndarray] = None
        self._uo_row: Optional[np.ndarray] = None
        self._uo_cap: int = 0
        self._uo_n: int = 0
        self._uo_sorted_dirty: bool = False

        # Exact os.pread byte telemetry & cumulative query statistics
        self.last_pread_box_bytes: int = 0
        self.last_pread_cand_bytes: int = 0
        self.last_pread_span_bytes: int = 0
        self.last_pread_total_bytes: int = 0
        self.total_blocks_read: int = 0
        self.total_bytes_read: int = 0
        self.total_read_ms: float = 0.0
        self.last_query_stats: dict[str, Any] = {}

        # NVMe Direct-I/O mode state (0 permanent host RAM on chronological streams; only < B tail staging!)
        self._blk_slot: Optional[_FDSlot] = None
        self._box_slot: Optional[_FDSlot] = None
        self._mbox_slot: Optional[_FDSlot] = None
        self._blk_file: Optional[Path] = None
        self._box_file: Optional[Path] = None
        self._mbox_file: Optional[Path] = None
        self._base_readonly: bool = False
        self._base_n_blocks: int = 0
        self._base_moment_n_blocks: int = 0
        self._delta_blk_slot: Optional[_FDSlot] = None
        self._delta_box_slot: Optional[_FDSlot] = None
        self._delta_mbox_slot: Optional[_FDSlot] = None
        self._delta_blk_file: Optional[Path] = None
        self._delta_box_file: Optional[Path] = None
        self._delta_mbox_file: Optional[Path] = None
        self._delta_session_cipher: Optional[Any] = None
        self._delta_layer_cipher: Optional[Any] = None
        self._n_blocks: int = 0
        self._tail_n: int = 0
        self._mbox_on_disk: bool = bool(self.disk_path is not None and self.enable_moment_residual)
        B, D = self.box_block_size, self.d_h
        # Packed block layout: K(B,D)i8 + V(B,D)i8 + ks(B,)f16 + vs(B,)f16 + pos(B,)i32
        self._blk_dtype = np.dtype(
            [
                ("k", np.int8, (B, D)),
                ("v", np.int8, (B, D)),
                ("ks", np.float16, (B,)),
                ("vs", np.float16, (B,)),
                ("pos", np.int32, (B,)),
            ],
            align=False,
        )
        if self._wht_bits > 0:
            from horizonkv.wht_quant import wht_any_record_bytes

            self._rk_wht = wht_any_record_bytes(D, self._wht_bits)
            self._disk_blk_dtype = np.dtype(
                [
                    ("k_wht", np.uint8, (B, self._rk_wht)),
                    ("v_wht", np.uint8, (B, self._rk_wht)),
                    ("pos", np.int32, (B,)),
                ],
                align=False,
            )
        else:
            self._disk_blk_dtype = self._blk_dtype
        # Packed box layout: bmin(D,)i8 + bmax(D,)i8 + bscale()f16 + pad(2B)
        self._box_dtype = np.dtype(
            [
                ("bmin", np.int8, (D,)),
                ("bmax", np.int8, (D,)),
                ("bscale", np.float16),
                ("pad", np.uint16),
            ],
            align=False,
        )
        self._blk_bytes: int = int(self._disk_blk_dtype.itemsize)
        self._box_bytes: int = int(self._box_dtype.itemsize)
        if self.enable_moment_residual:
            from horizonkv.eps_attention import moment_box_dtype

            self._mbox_inner_dtype = moment_box_dtype(D)
            self._mbox_dtype: Optional[np.dtype] = np.dtype(
                [("mbox", self._mbox_inner_dtype), ("pos_lo", "<i4"), ("pos_hi", "<i4")],
                align=False,
            )
            self._mbox_bytes: int = int(self._mbox_dtype.itemsize)
        else:
            self._mbox_inner_dtype = None
            self._mbox_dtype = None
            self._mbox_bytes = 0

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
            self._layer_cipher = self._session_cipher.for_layer(int(cipher_layer_id))
        self.encrypt_l4: bool = self._layer_cipher is not None
        self._raw_disk_blk_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._blk_bytes) if self._layer_cipher is not None else self._blk_bytes
        )
        self._disk_blk_bytes: int = (
            ((self._raw_disk_blk_bytes + 4095) // 4096) * 4096 if self.sector_align else self._raw_disk_blk_bytes
        )
        self._disk_box_bytes: int = (
            self._layer_cipher.disk_record_bytes(self._box_bytes) if self._layer_cipher is not None else self._box_bytes
        )
        self._disk_mbox_bytes: int = (
            (self._layer_cipher.disk_record_bytes(self._mbox_bytes) if self._layer_cipher is not None else self._mbox_bytes)
            if self._mbox_bytes > 0
            else 0
        )

        if self.disk_path is not None and not _open_existing:
            self._open_disk_files(self.disk_path, truncate=True, readonly=False)

    @property
    def _blk_fd(self) -> int:
        return _L4_FD_POOL.ensure_open(self._blk_slot)

    @property
    def _box_fd(self) -> int:
        return _L4_FD_POOL.ensure_open(self._box_slot)

    @property
    def _delta_blk_fd(self) -> int:
        return _L4_FD_POOL.ensure_open(self._delta_blk_slot)

    @property
    def _delta_box_fd(self) -> int:
        return _L4_FD_POOL.ensure_open(self._delta_box_slot)

    def _pwrite_base_blocks(self, b0: int, blk_raw: bytes, box_raw: bytes) -> None:
        """Write raw packed `(blk, box)` bytes directly to base slots through the FD pool."""
        assert self._blk_slot is not None and self._box_slot is not None
        with _L4_FD_POOL.lease(self._blk_slot) as bfd:
            _pwrite_all(bfd, blk_raw, b0 * self._disk_blk_bytes)
        with _L4_FD_POOL.lease(self._box_slot) as xfd:
            _pwrite_all(xfd, box_raw, b0 * self._disk_box_bytes)

    def _pwrite_base_mbox(self, b0: int, mbox_raw: bytes) -> None:
        """Write raw packed `.mbox` bytes directly to the base mbox slot through the FD pool."""
        assert self._mbox_slot is not None
        with _L4_FD_POOL.lease(self._mbox_slot) as mfd:
            _pwrite_all(mfd, mbox_raw, b0 * self._disk_mbox_bytes)

    def _open_disk_files(
        self,
        path: Path,
        *,
        truncate: bool,
        readonly: bool = False,
        blk_file: Optional[Path] = None,
        box_file: Optional[Path] = None,
        mbox_file: Optional[Path] = None,
    ) -> None:
        _ensure_nofile_limit(4096)
        B, D = self.box_block_size, self.d_h
        self._blk_file = blk_file if blk_file is not None else Path(f"{path}.blk")
        self._box_file = box_file if box_file is not None else Path(f"{path}.box")
        self._mbox_file = (
            (mbox_file if mbox_file is not None else Path(f"{path}.mbox"))
            if self.enable_moment_residual
            else None
        )
        self._base_readonly = bool(readonly)
        if readonly:
            if self._blk_file.exists():
                self._blk_slot = _L4_FD_POOL.register(self._blk_file, flags=os.O_RDONLY, readonly=True)
            if self._box_file.exists():
                try:
                    self._box_slot = _L4_FD_POOL.register(self._box_file, flags=os.O_RDONLY, readonly=True)
                except Exception:
                    _L4_FD_POOL.retire(self._blk_slot)
                    self._blk_slot = None
                    raise
            if self._mbox_file is not None and self._mbox_file.exists():
                try:
                    self._mbox_slot = _L4_FD_POOL.register(self._mbox_file, flags=os.O_RDONLY, readonly=True)
                except Exception:
                    _L4_FD_POOL.retire(self._box_slot)
                    _L4_FD_POOL.retire(self._blk_slot)
                    self._box_slot = None
                    self._blk_slot = None
                    raise
        else:
            self._blk_file.parent.mkdir(parents=True, exist_ok=True)
            self._box_file.parent.mkdir(parents=True, exist_ok=True)
            flags = os.O_CREAT | os.O_RDWR | (os.O_TRUNC if truncate else 0)
            self._blk_slot = _L4_FD_POOL.register(self._blk_file, flags=flags, readonly=False, mode=0o600)
            try:
                self._box_slot = _L4_FD_POOL.register(self._box_file, flags=flags, readonly=False, mode=0o600)
                if self._mbox_file is not None:
                    self._mbox_file.parent.mkdir(parents=True, exist_ok=True)
                    self._mbox_slot = _L4_FD_POOL.register(self._mbox_file, flags=flags, readonly=False, mode=0o600)
            except Exception:
                _L4_FD_POOL.retire(self._box_slot)
                _L4_FD_POOL.retire(self._blk_slot)
                self._box_slot = None
                self._blk_slot = None
                if truncate:
                    self._blk_file.unlink(missing_ok=True)
                    self._box_file.unlink(missing_ok=True)
                raise
        self._tail_k = np.empty((B, D), dtype=np.int8)
        self._tail_v = np.empty((B, D), dtype=np.int8)
        self._tail_ks = np.empty((B,), dtype=np.float16)
        self._tail_vs = np.empty((B,), dtype=np.float16)
        self._tail_pos = np.full((B,), -1, dtype=np.int32)

    def _ensure_delta_files(self) -> None:
        """Lazily open isolated append-only delta files through the bounded FD pool."""
        need_mbox = self._mbox_on_disk and self._delta_mbox_slot is None
        if self._delta_blk_slot is not None and self._delta_box_slot is not None and not need_mbox:
            return
        _ensure_nofile_limit(4096)
        tag = f".hkv_gqa_delta_{os.getpid()}_{uuid.uuid4().hex[:8]}"
        parent = Path(tempfile.gettempdir())
        flags = os.O_CREAT | os.O_RDWR | os.O_TRUNC
        if self._delta_blk_slot is None or self._delta_box_slot is None:
            d_blk = parent / f"{tag}.blk"
            d_box = parent / f"{tag}.box"
            bslot = _L4_FD_POOL.register(d_blk, flags=flags, readonly=False, mode=0o600)
            try:
                xslot = _L4_FD_POOL.register(d_box, flags=flags, readonly=False, mode=0o600)
            except Exception:
                _L4_FD_POOL.retire(bslot)
                d_blk.unlink(missing_ok=True)
                raise
            self._delta_blk_file = d_blk
            self._delta_box_file = d_box
            self._delta_blk_slot = bslot
            self._delta_box_slot = xslot
        if self._mbox_on_disk and self._delta_mbox_slot is None:
            d_mbox = parent / f"{tag}.mbox"
            self._delta_mbox_slot = _L4_FD_POOL.register(d_mbox, flags=flags, readonly=False, mode=0o600)
            self._delta_mbox_file = d_mbox
        if self._layer_cipher is not None and self._delta_layer_cipher is None:
            from horizonkv.crypto import L4SessionCipher

            self._delta_session_cipher = L4SessionCipher(master_key=None, ephemeral=True)
            self._delta_layer_cipher = self._delta_session_cipher.for_layer(self._layer_cipher.layer_idx)

    def _pad_blk_records(self, raw: bytes, cnt: int) -> bytes:
        if (not self.sector_align) or self._disk_blk_bytes == self._raw_disk_blk_bytes or cnt <= 0:
            return raw
        out = np.zeros((cnt, self._disk_blk_bytes), dtype=np.uint8)
        out[:, : self._raw_disk_blk_bytes] = np.frombuffer(raw, dtype=np.uint8).reshape(cnt, self._raw_disk_blk_bytes)
        return out.tobytes()

    def _unpad_blk_records(self, raw: bytes, cnt: int) -> bytes:
        if (not self.sector_align) or self._disk_blk_bytes == self._raw_disk_blk_bytes or cnt <= 0:
            return raw
        return np.ascontiguousarray(
            np.frombuffer(raw, dtype=np.uint8).reshape(cnt, self._disk_blk_bytes)[:, : self._raw_disk_blk_bytes]
        ).tobytes()

    def _pread_blk_range_plain(self, b0: int, cnt: int) -> tuple[bytes, int]:
        """Read (and unpad/decrypt) contiguous block range `[b0, b0 + cnt)` across base + delta FDs."""
        if cnt <= 0:
            return b"", 0
        t0 = time.perf_counter()
        bsz = self._disk_blk_bytes
        if not self._base_readonly or self._delta_blk_slot is None or (b0 + cnt) <= self._base_n_blocks:
            assert self._blk_slot is not None
            with _L4_FD_POOL.lease(self._blk_slot) as fd:
                raw = _pread_all(fd, cnt * bsz, b0 * bsz)
            rb = len(raw)
            unp = self._unpad_blk_records(raw, cnt)
            plain = self._layer_cipher.decrypt_records("blk", b0, unp, self._blk_bytes) if self._layer_cipher is not None else unp
        elif b0 >= self._base_n_blocks:
            local_b0 = b0 - self._base_n_blocks
            with _L4_FD_POOL.lease(self._delta_blk_slot) as fd:
                raw = _pread_all(fd, cnt * bsz, local_b0 * bsz)
            rb = len(raw)
            unp = self._unpad_blk_records(raw, cnt)
            plain = self._delta_layer_cipher.decrypt_records("blk", b0, unp, self._blk_bytes) if self._delta_layer_cipher is not None else unp
        else:
            n_base = self._base_n_blocks - b0
            n_delta = cnt - n_base
            assert self._blk_slot is not None
            with _L4_FD_POOL.lease(self._blk_slot) as bfd:
                raw_b = _pread_all(bfd, n_base * bsz, b0 * bsz)
            with _L4_FD_POOL.lease(self._delta_blk_slot) as dfd:
                raw_d = _pread_all(dfd, n_delta * bsz, 0)
            rb = len(raw_b) + len(raw_d)
            unp_b = self._unpad_blk_records(raw_b, n_base)
            unp_d = self._unpad_blk_records(raw_d, n_delta)
            if self._layer_cipher is not None:
                unp_b = self._layer_cipher.decrypt_records("blk", b0, unp_b, self._blk_bytes)
            if self._delta_layer_cipher is not None:
                unp_d = self._delta_layer_cipher.decrypt_records("blk", self._base_n_blocks, unp_d, self._blk_bytes)
            plain = unp_b + unp_d
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_blocks_read += cnt
        self.total_bytes_read += rb
        self.total_read_ms += dt_ms
        return plain, rb

    def _pread_box_range_plain(self, b0: int, cnt: int) -> tuple[bytes, int]:
        """Read (and decrypt) contiguous box range `[b0, b0 + cnt)` across base + delta FDs."""
        if cnt <= 0:
            return b"", 0
        t0 = time.perf_counter()
        xsz = self._disk_box_bytes
        if not self._base_readonly or self._delta_box_slot is None or (b0 + cnt) <= self._base_n_blocks:
            assert self._box_slot is not None
            with _L4_FD_POOL.lease(self._box_slot) as fd:
                raw = _pread_all(fd, cnt * xsz, b0 * xsz)
            rb = len(raw)
            plain = self._layer_cipher.decrypt_records("box", b0, raw, self._box_bytes) if self._layer_cipher is not None else raw
        elif b0 >= self._base_n_blocks:
            local_b0 = b0 - self._base_n_blocks
            with _L4_FD_POOL.lease(self._delta_box_slot) as fd:
                raw = _pread_all(fd, cnt * xsz, local_b0 * xsz)
            rb = len(raw)
            plain = self._delta_layer_cipher.decrypt_records("box", b0, raw, self._box_bytes) if self._delta_layer_cipher is not None else raw
        else:
            n_base = self._base_n_blocks - b0
            n_delta = cnt - n_base
            assert self._box_slot is not None
            with _L4_FD_POOL.lease(self._box_slot) as bfd:
                raw_b = _pread_all(bfd, n_base * xsz, b0 * xsz)
            with _L4_FD_POOL.lease(self._delta_box_slot) as dfd:
                raw_d = _pread_all(dfd, n_delta * xsz, 0)
            rb = len(raw_b) + len(raw_d)
            if self._layer_cipher is not None:
                raw_b = self._layer_cipher.decrypt_records("box", b0, raw_b, self._box_bytes)
            if self._delta_layer_cipher is not None:
                raw_d = self._delta_layer_cipher.decrypt_records("box", self._base_n_blocks, raw_d, self._box_bytes)
            plain = raw_b + raw_d
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_bytes_read += rb
        self.total_read_ms += dt_ms
        return plain, rb

    def _pread_mbox_range_plain(self, b0: int, cnt: int) -> tuple[bytes, int]:
        """Read (and decrypt) contiguous `.mbox` range `[b0, b0 + cnt)` across base + delta FDs."""
        if cnt <= 0:
            return b"", 0
        t0 = time.perf_counter()
        msz = self._disk_mbox_bytes
        base_m = self._base_moment_n_blocks
        if not self._base_readonly or self._delta_mbox_slot is None or (b0 + cnt) <= base_m:
            assert self._mbox_slot is not None
            with _L4_FD_POOL.lease(self._mbox_slot) as fd:
                raw = _pread_all(fd, cnt * msz, b0 * msz)
            rb = len(raw)
            plain = self._layer_cipher.decrypt_records("mbox", b0, raw, self._mbox_bytes) if self._layer_cipher is not None else raw
        elif b0 >= base_m:
            local_b0 = b0 - base_m
            with _L4_FD_POOL.lease(self._delta_mbox_slot) as fd:
                raw = _pread_all(fd, cnt * msz, local_b0 * msz)
            rb = len(raw)
            plain = self._delta_layer_cipher.decrypt_records("mbox", b0, raw, self._mbox_bytes) if self._delta_layer_cipher is not None else raw
        else:
            n_base = base_m - b0
            n_delta = cnt - n_base
            assert self._mbox_slot is not None
            with _L4_FD_POOL.lease(self._mbox_slot) as bfd:
                raw_b = _pread_all(bfd, n_base * msz, b0 * msz)
            with _L4_FD_POOL.lease(self._delta_mbox_slot) as dfd:
                raw_d = _pread_all(dfd, n_delta * msz, 0)
            rb = len(raw_b) + len(raw_d)
            if self._layer_cipher is not None:
                raw_b = self._layer_cipher.decrypt_records("mbox", b0, raw_b, self._mbox_bytes)
            if self._delta_layer_cipher is not None:
                raw_d = self._delta_layer_cipher.decrypt_records("mbox", base_m, raw_d, self._mbox_bytes)
            plain = raw_b + raw_d
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self.total_bytes_read += rb
        self.total_read_ms += dt_ms
        return plain, rb

    @property
    def is_disk(self) -> bool:
        return self.disk_path is not None

    @property
    def _is_chronological(self) -> bool:
        return self._sorted

    @_is_chronological.setter
    def _is_chronological(self, value: bool) -> None:
        self._sorted = bool(value)

    @property
    def n_pages(self) -> int:
        return self.n_tok // max(1, self.page_size)

    def close(self) -> None:
        for attr in ("_blk_slot", "_box_slot", "_mbox_slot", "_delta_blk_slot", "_delta_box_slot", "_delta_mbox_slot"):
            slot = getattr(self, attr, None)
            if slot is not None:
                setattr(self, attr, None)
                _L4_FD_POOL.retire(slot)
        for p in (self._delta_blk_file, self._delta_box_file, self._delta_mbox_file):
            if p is not None:
                try:
                    p.unlink(missing_ok=True)
                except Exception:
                    pass
        self._delta_blk_file = None
        self._delta_box_file = None
        self._delta_mbox_file = None
        if self._unlink_on_close:
            for p in (self._blk_file, self._box_file, self._mbox_file):
                if p is not None:
                    try:
                        p.unlink(missing_ok=True)
                    except Exception:
                        pass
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

    def __del__(self) -> None:
        self.close()

    def _ensure_cap(self, need: int) -> None:
        if need <= self._cap and self._k is not None:
            return
        new_cap = max(512, self._cap * 2)
        while new_cap < need:
            new_cap *= 2
        D = self.d_h
        nk = np.empty((new_cap, D), dtype=np.int8)
        nv = np.empty((new_cap, D), dtype=np.int8)
        nks = np.empty((new_cap,), dtype=np.float16)
        nvs = np.empty((new_cap,), dtype=np.float16)
        npos = np.full((new_cap,), -1, dtype=np.int32)
        if self.n_tok > 0 and self._k is not None:
            n = self.n_tok
            nk[:n] = self._k[:n]
            nv[:n] = self._v[:n]
            nks[:n] = self._ks[:n]
            nvs[:n] = self._vs[:n]
            npos[:n] = self._pos[:n]
        self._k, self._v = nk, nv
        self._ks, self._vs = nks, nvs
        self._pos = npos
        self._cap = new_cap

    def _ensure_uo_cap(self, need: int) -> None:
        if need <= self._uo_cap and self._uo_pos is not None and self._uo_row is not None:
            return
        new_cap = max(64, self._uo_cap * 2)
        while new_cap < need:
            new_cap *= 2
        npos = np.empty((new_cap,), dtype=np.int32)
        nrow = np.empty((new_cap,), dtype=np.int32)
        if self._uo_n > 0 and self._uo_pos is not None and self._uo_row is not None:
            n = self._uo_n
            npos[:n] = self._uo_pos[:n]
            nrow[:n] = self._uo_row[:n]
        self._uo_pos = npos
        self._uo_row = nrow
        self._uo_cap = new_cap

    def _rebuild_uo_index_all(self) -> None:
        """Rebuild the compact `(pos, row)` index in bounded 16 MiB chunks from disk blocks + RAM tail."""
        n = self.n_tok
        if n == 0:
            self._uo_n = 0
            self._uo_sorted_dirty = False
            return
        self._ensure_uo_cap(n)
        ptr = 0
        if not self.is_disk:
            self._uo_pos[:n] = self._pos[:n]
            self._uo_row[:n] = np.arange(n, dtype=np.int32)
            self._uo_n = n
            self._uo_sorted_dirty = True
            return
        if self._n_blocks > 0:
            bsz = self._disk_blk_bytes
            chunk_blks = max(1, (16 * 1024 * 1024) // max(1, bsz))
            for b0 in range(0, self._n_blocks, chunk_blks):
                b1 = min(b0 + chunk_blks, self._n_blocks)
                cnt = b1 - b0
                raw, _ = self._pread_blk_range_plain(b0, cnt)
                blks = np.frombuffer(raw, dtype=self._disk_blk_dtype, count=cnt)
                p_disk = blks["pos"].reshape(-1)
                nd = int(p_disk.size)
                self._uo_pos[ptr : ptr + nd] = p_disk
                self._uo_row[ptr : ptr + nd] = np.arange(ptr, ptr + nd, dtype=np.int32)
                ptr += nd
        if self._tail_n > 0:
            tn = self._tail_n
            self._uo_pos[ptr : ptr + tn] = self._tail_pos[:tn]
            self._uo_row[ptr : ptr + tn] = np.arange(ptr, ptr + tn, dtype=np.int32)
            ptr += tn
        self._uo_n = ptr
        self._uo_sorted_dirty = True

    def _ensure_uo_sorted(self) -> None:
        """Lazily sort the unordered `(pos, row)` index by ascending document position (never mutates arrival order)."""
        if self._uo_pos is None or self._uo_row is None or self._uo_n != self.n_tok:
            self._rebuild_uo_index_all()
        if self._uo_sorted_dirty and self._uo_n > 1:
            n = self._uo_n
            order = np.argsort(self._uo_pos[:n], kind="mergesort")
            self._uo_pos[:n] = self._uo_pos[:n][order]
            self._uo_row[:n] = self._uo_row[:n][order]
            self._uo_sorted_dirty = False

    def _pack_blocks_and_boxes(
        self,
        k_b: np.ndarray,    # (nb, B, D) int8
        v_b: np.ndarray,    # (nb, B, D) int8
        ks_b: np.ndarray,   # (nb, B) float16
        vs_b: np.ndarray,   # (nb, B) float16
        pos_b: np.ndarray,  # (nb, B) int32
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pack `(nb, B)` rows into `_disk_blk_dtype` (int8 or centered WHT-4/3) + sound `_box_dtype`."""
        nb = int(k_b.shape[0])
        B, D = self.box_block_size, self.d_h
        if self._wht_bits == 0:
            blks = np.empty((nb,), dtype=self._blk_dtype)
            blks["k"] = k_b
            blks["v"] = v_b
            blks["ks"] = ks_b
            blks["vs"] = vs_b
            blks["pos"] = pos_b
            bmin, bmax, bscale = _compute_sound_box_bounds(k_b, ks_b)
        else:
            from horizonkv.wht_quant import wht_dequantize_any, wht_quantize_any

            kf = (k_b.astype(np.float32) * ks_b.astype(np.float32)[:, :, None]).reshape(nb * B, D)
            vf = (v_b.astype(np.float32) * vs_b.astype(np.float32)[:, :, None]).reshape(nb * B, D)
            if self._wht_mu_k is None:
                n_cal = min(nb * B, 64)
                self._wht_mu_k = kf[:n_cal].mean(axis=0, dtype=np.float64).astype(np.float32)
                self._wht_mu_v = vf[:n_cal].mean(axis=0, dtype=np.float64).astype(np.float32)
            k_wht = wht_quantize_any(kf - self._wht_mu_k[None, :], bits=self._wht_bits)
            v_wht = wht_quantize_any(vf - self._wht_mu_v[None, :], bits=self._wht_bits)

            blks = np.empty((nb,), dtype=self._disk_blk_dtype)
            blks["k_wht"] = k_wht.reshape(nb, B, self._rk_wht)
            blks["v_wht"] = v_wht.reshape(nb, B, self._rk_wht)
            blks["pos"] = pos_b

            k_rec = wht_dequantize_any(k_wht, dim=D, bits=self._wht_bits) + self._wht_mu_k[None, :]
            bmin, bmax, bscale = _compute_sound_box_bounds_f32(k_rec.reshape(nb, B, D))

        boxes = np.empty((nb,), dtype=self._box_dtype)
        boxes["bmin"] = bmin
        boxes["bmax"] = bmax
        boxes["bscale"] = bscale
        boxes["pad"] = 0
        return blks, boxes

    def _decode_disk_blocks_raw(self, raw: bytes, cnt: int) -> np.ndarray:
        """Decode `cnt` raw `_disk_blk_dtype` records into in-memory `self._blk_dtype`."""
        if self._wht_bits == 0:
            return np.frombuffer(raw, dtype=self._blk_dtype, count=cnt)
        from horizonkv.wht_quant import wht_dequantize_any

        B, D = self.box_block_size, self.d_h
        warr = np.frombuffer(raw, dtype=self._disk_blk_dtype, count=cnt)
        k_rec = wht_dequantize_any(warr["k_wht"].reshape(cnt * B, self._rk_wht), dim=D, bits=self._wht_bits)
        v_rec = wht_dequantize_any(warr["v_wht"].reshape(cnt * B, self._rk_wht), dim=D, bits=self._wht_bits)
        if self._wht_mu_k is not None:
            k_rec = k_rec + self._wht_mu_k[None, :]
        if self._wht_mu_v is not None:
            v_rec = v_rec + self._wht_mu_v[None, :]
        k_i8, ks_f16 = _quant_int8_rows_np(k_rec)
        v_i8, vs_f16 = _quant_int8_rows_np(v_rec)
        out = np.empty((cnt,), dtype=self._blk_dtype)
        out["k"] = k_i8.reshape(cnt, B, D)
        out["v"] = v_i8.reshape(cnt, B, D)
        out["ks"] = ks_f16.reshape(cnt, B)
        out["vs"] = vs_f16.reshape(cnt, B)
        out["pos"] = warr["pos"]
        return out

    def _write_blocks_disk(
        self,
        k_b: np.ndarray,    # (nb, B, D) int8
        v_b: np.ndarray,    # (nb, B, D) int8
        ks_b: np.ndarray,   # (nb, B) float16
        vs_b: np.ndarray,   # (nb, B) float16
        pos_b: np.ndarray,  # (nb, B) int32
    ) -> None:
        nb = int(k_b.shape[0])
        if nb == 0:
            return
        blks, boxes = self._pack_blocks_and_boxes(k_b, v_b, ks_b, vs_b, pos_b)

        blk_raw = blks.tobytes()
        box_raw = boxes.tobytes()
        if self._base_readonly:
            self._ensure_delta_files()
            active_cipher = self._delta_layer_cipher
        else:
            active_cipher = self._layer_cipher
        if active_cipher is not None:
            blk_raw = active_cipher.encrypt_records("blk", self._n_blocks, blk_raw, self._blk_bytes)
            box_raw = active_cipher.encrypt_records("box", self._n_blocks, box_raw, self._box_bytes)
        blk_raw = self._pad_blk_records(blk_raw, nb)
        if self._base_readonly:
            local_b = self._n_blocks - self._base_n_blocks
            assert self._delta_blk_slot is not None and self._delta_box_slot is not None
            with _L4_FD_POOL.lease(self._delta_blk_slot) as dfd:
                _pwrite_all(dfd, blk_raw, local_b * self._disk_blk_bytes)
            with _L4_FD_POOL.lease(self._delta_box_slot) as dxfd:
                _pwrite_all(dxfd, box_raw, local_b * self._disk_box_bytes)
        else:
            blk_off = self._n_blocks * self._disk_blk_bytes
            box_off = self._n_blocks * self._disk_box_bytes
            assert self._blk_slot is not None and self._box_slot is not None
            with _L4_FD_POOL.lease(self._blk_slot) as bfd:
                _pwrite_all(bfd, blk_raw, blk_off)
            with _L4_FD_POOL.lease(self._box_slot) as xfd:
                _pwrite_all(xfd, box_raw, box_off)
        self._n_blocks += nb
        if self.enable_moment_residual:
            self._append_moment_boxes_from_int8(k_b, v_b, ks_b, vs_b, pos_b)

    def _append_moment_boxes_from_int8(
        self,
        k_b: np.ndarray,    # (nb, B, D) int8
        v_b: np.ndarray,    # (nb, B, D) int8
        ks_b: np.ndarray,   # (nb, B) f16
        vs_b: np.ndarray,   # (nb, B) f16
        pos_b: np.ndarray,  # (nb, B) i32
    ) -> None:
        from horizonkv.eps_attention import pack_moment_boxes

        nb = int(k_b.shape[0])
        if nb == 0:
            return
        kf = k_b.astype(np.float32) * ks_b.astype(np.float32)[:, :, None]
        vf = v_b.astype(np.float32) * vs_b.astype(np.float32)[:, :, None]
        if self._m_mu_k is None:
            self._m_mu_k = kf.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
            self._m_mu_v = vf.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
        mboxes = pack_moment_boxes(kf - self._m_mu_k[None, None, :], vf - self._m_mu_v[None, None, :])
        plo = pos_b.min(axis=1).astype(np.int32)
        phi = pos_b.max(axis=1).astype(np.int32)
        if self._mbox_on_disk and self._mbox_dtype is not None:
            mrec = np.empty((nb,), dtype=self._mbox_dtype)
            mrec["mbox"] = mboxes
            mrec["pos_lo"] = plo
            mrec["pos_hi"] = phi
            mbox_raw = mrec.tobytes()
            start_b = self._moment_n_blocks
            if self._base_readonly:
                self._ensure_delta_files()
                active_cipher = self._delta_layer_cipher
                if active_cipher is not None:
                    mbox_raw = active_cipher.encrypt_records("mbox", start_b, mbox_raw, self._mbox_bytes)
                local_b = start_b - self._base_moment_n_blocks
                assert self._delta_mbox_slot is not None
                with _L4_FD_POOL.lease(self._delta_mbox_slot) as dmfd:
                    _pwrite_all(dmfd, mbox_raw, local_b * self._disk_mbox_bytes)
            else:
                active_cipher = self._layer_cipher
                if active_cipher is not None:
                    mbox_raw = active_cipher.encrypt_records("mbox", start_b, mbox_raw, self._mbox_bytes)
                assert self._mbox_slot is not None
                with _L4_FD_POOL.lease(self._mbox_slot) as mfd:
                    _pwrite_all(mfd, mbox_raw, start_b * self._disk_mbox_bytes)
            self._moment_n_blocks += nb
            return

        if self._moment_boxes is None or self._moment_n_blocks == 0:
            self._moment_boxes = mboxes
            self._moment_pos_lo = plo
            self._moment_pos_hi = phi
            self._moment_n_blocks = nb
        else:
            self._moment_boxes = np.concatenate([self._moment_boxes[: self._moment_n_blocks], mboxes], axis=0)
            self._moment_pos_lo = np.concatenate([self._moment_pos_lo[: self._moment_n_blocks], plo], axis=0)
            self._moment_pos_hi = np.concatenate([self._moment_pos_hi[: self._moment_n_blocks], phi], axis=0)
            self._moment_n_blocks += nb

    def _ensure_ram_moment_boxes(self) -> None:
        if self.is_disk or not self.enable_moment_residual:
            return
        B = self.box_block_size
        full_nb = self.n_tok // B
        if full_nb <= self._moment_n_blocks:
            return
        b0 = self._moment_n_blocks
        s0, s1 = b0 * B, full_nb * B
        nb = full_nb - b0
        self._append_moment_boxes_from_int8(
            self._k[s0:s1].reshape(nb, B, self.d_h),
            self._v[s0:s1].reshape(nb, B, self.d_h),
            self._ks[s0:s1].reshape(nb, B),
            self._vs[s0:s1].reshape(nb, B),
            self._pos[s0:s1].reshape(nb, B),
        )

    def compute_pruned_tail_residual_gibbs(
        self,
        q_heads: np.ndarray,                      # (N_REP, C, D) float32
        fetched_positions: Optional[np.ndarray],  # (P_l4,) int32 or None
        dedupe_cut: int,
        attn_scale: float,
        *,
        chunk_blocks: int = 16384,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Vectorized Zero-Drop Value Moment Residual + Gibbs calibration `(k_res, v_res, log_z_res, log_neff)`.

        Streams `.mbox` records from NVMe in bounded chunks when `_mbox_on_disk=True` (0 B persistent
        moment-box Host RAM!) or reads RAM `_moment_boxes` in RAM mode. Returns arrays shaped:
          - `k_res`: `(N_REP, C, D)` float32 (uncentered weighted pruned key centroid)
          - `v_res`: `(N_REP, C, D)` float32 (uncentered weighted pruned value centroid)
          - `log_z_res`: `(N_REP, C, 1)` float32 (exact log partition weight on refresh step)
          - `log_neff`: `(N_REP, C, 1)` float32 (Gibbs variational effective log-count for `ri > 1` GPU recalibration)
        """
        if not self.enable_moment_residual:
            return None
        if not self.is_disk:
            self._ensure_ram_moment_boxes()
        nb = self._moment_n_blocks
        if nb <= 0 or self._m_mu_k is None or self._m_mu_v is None:
            return None
        if self._mbox_on_disk:
            if self._mbox_slot is None and self._delta_mbox_slot is None:
                return None
        elif self._moment_boxes is None:
            return None

        n_rep, C, D = q_heads.shape
        Q = n_rep * C
        q_flat32 = np.ascontiguousarray(q_heads, dtype=np.float32).reshape(Q, D)
        q_flat64 = q_flat32.astype(np.float64)
        mu_k64 = self._m_mu_k.astype(np.float64)
        mu_v64 = self._m_mu_v.astype(np.float64)
        sc = float(attn_scale)
        q_mu = (q_flat64 @ mu_k64) * sc  # (Q,)

        fp_sorted: Optional[np.ndarray] = None
        if fetched_positions is not None and fetched_positions.size > 0:
            fp_sorted = np.sort(np.asarray(fetched_positions, dtype=np.int32).reshape(-1))

        m_run = np.full((Q,), -np.inf, dtype=np.float64)
        z_run = np.zeros((Q,), dtype=np.float64)
        num_dk = np.zeros((Q, D), dtype=np.float64)
        num_dv = np.zeros((Q, D), dtype=np.float64)
        n_pruned_tot = 0
        ded_i = int(dedupe_cut)

        def _accum_chunk(boxes_c: np.ndarray, plo_c: np.ndarray, phi_c: np.ndarray) -> None:
            nonlocal m_run, z_run, num_dk, num_dv, n_pruned_tot
            elig = phi_c < ded_i
            if fp_sorted is not None:
                idx_lo = np.searchsorted(fp_sorted, plo_c, side="left")
                idx_hi = np.searchsorted(fp_sorted, phi_c, side="right")
                elig &= (idx_lo == idx_hi)
            if not np.any(elig):
                return
            pr = np.flatnonzero(elig)
            n_pruned_tot += int(pr.size)
            # Extract only the 5 needed fields without copying the full structured record,
            # and keep the (P, D) BLAS products in float32 by folding per-block scales into (Q, P).
            k_mu_f32 = boxes_c["k_mu"][pr].astype(np.float32)       # (P, D)
            v_bar_f32 = boxes_c["v_bar"][pr].astype(np.float32)     # (P, D)
            k_sc_f32 = boxes_c["k_scale"][pr].astype(np.float32)    # (P,)
            v_sc_f32 = boxes_c["v_scale"][pr].astype(np.float32)    # (P,)
            ntok_p = boxes_c["n_tok"][pr].astype(np.float64)        # (P,)

            dots_f32 = q_flat32 @ k_mu_f32.T                        # (Q, P) float32 BLAS
            s_mat = dots_f32.astype(np.float64) * (k_sc_f32.astype(np.float64)[None, :] * sc) + q_mu[:, None]
            m_c = s_mat.max(axis=1)
            m_new = np.maximum(m_run, m_c)
            alpha = np.where(np.isfinite(m_run), np.exp(np.clip(m_run - m_new, -700.0, 0.0)), 0.0)
            w = np.exp(np.clip(s_mat - m_new[:, None], -700.0, 0.0)) * ntok_p[None, :]  # (Q, P) float64
            z_run = z_run * alpha + w.sum(axis=1)
            wk32 = (w * k_sc_f32.astype(np.float64)[None, :]).astype(np.float32)
            wv32 = (w * v_sc_f32.astype(np.float64)[None, :]).astype(np.float32)
            num_dk = num_dk * alpha[:, None] + (wk32 @ k_mu_f32).astype(np.float64)
            num_dv = num_dv * alpha[:, None] + (wv32 @ v_bar_f32).astype(np.float64)
            m_run = m_new

        if self._mbox_on_disk and self._mbox_dtype is not None:
            for b0 in range(0, nb, chunk_blocks):
                b1 = min(b0 + chunk_blocks, nb)
                cnt = b1 - b0
                raw, _ = self._pread_mbox_range_plain(b0, cnt)
                mrec = np.frombuffer(raw, dtype=self._mbox_dtype, count=cnt)
                _accum_chunk(mrec["mbox"], mrec["pos_lo"], mrec["pos_hi"])
        else:
            assert self._moment_boxes is not None and self._moment_pos_lo is not None and self._moment_pos_hi is not None
            _accum_chunk(self._moment_boxes[:nb], self._moment_pos_lo[:nb], self._moment_pos_hi[:nb])

        if n_pruned_tot == 0:
            return None
        valid = z_run > 0.0
        if not np.any(valid):
            return None

        safe_z = np.where(valid, z_run, 1.0)
        k_res64 = np.where(valid[:, None], (num_dk / safe_z[:, None]) + mu_k64[None, :], 0.0)
        v_res64 = np.where(valid[:, None], (num_dv / safe_z[:, None]) + mu_v64[None, :], 0.0)
        log_z64 = np.where(valid, np.log(safe_z) + m_run, -np.inf)

        # Exact Gibbs anchor at t0: log_neff = log_z(t0) - (q(t0) . k_res) * scale so that
        # log_neff + (q(t0) . k_res) * scale == log_z(t0) identically (never inflate mass on peaked heads).
        s_res = np.sum(q_flat64 * k_res64, axis=-1) * sc
        log_neff64 = np.where(valid, log_z64 - s_res, -np.inf)

        return (
            k_res64.astype(np.float32).reshape(n_rep, C, D),
            v_res64.astype(np.float32).reshape(n_rep, C, D),
            log_z64.astype(np.float32).reshape(n_rep, C, 1),
            log_neff64.astype(np.float32).reshape(n_rep, C, 1),
        )

    def compute_pruned_tail_residual(
        self,
        q_heads: np.ndarray,                  # (N_REP, C, D) float32
        fetched_positions: Optional[np.ndarray],  # (P_l4,) int32 or None
        dedupe_cut: int,
        attn_scale: float,
    ) -> Optional[tuple[np.ndarray, np.ndarray]]:
        """Compute exact 1-slot Zero-Drop Value Moment Residual `(v_res, log_z_res)` for pruned cold blocks.

        Returns `(v_res: (N_REP, C, D) f32, log_z_res: (N_REP, C, 1) f32)` or `None` if no blocks are pruned.
        """
        res = self.compute_pruned_tail_residual_gibbs(
            q_heads, fetched_positions, dedupe_cut=dedupe_cut, attn_scale=attn_scale
        )
        if res is None:
            return None
        _, v_res, log_z_res, _ = res
        return v_res, log_z_res

    def _read_blocks_disk_counted(self, blk_ids: np.ndarray) -> tuple[np.ndarray, int]:
        """Read sorted unique block IDs from NVMe into one preallocated array using QD=16 parallel pread runs."""
        nb = int(blk_ids.shape[0])
        if nb == 0:
            return np.empty((0,), dtype=self._blk_dtype), 0

        runs: list[tuple[int, int, int, int]] = []
        s0 = 0
        for i in range(1, nb):
            if int(blk_ids[i]) != int(blk_ids[i - 1]) + 1:
                runs.append((s0, i, int(blk_ids[s0]), int(blk_ids[i - 1]) + 1))
                s0 = i
        runs.append((s0, nb, int(blk_ids[s0]), int(blk_ids[nb - 1]) + 1))

        # For WHT-encoded blocks across multiple scattered runs, gather raw disk records first and
        # run ONE batched Zig SIMD dequantize call instead of per-run Python dispatch overhead!
        if self._wht_bits > 0 and len(runs) > 1:
            raw_parts: list[bytes] = [b""] * len(runs)
            if len(runs) <= 4:
                read_bytes = 0
                for ri, (_, _, bl, bh) in enumerate(runs):
                    raw, rb = self._pread_blk_range_plain(bl, bh - bl)
                    raw_parts[ri] = raw
                    read_bytes += rb
            else:
                pool = _get_nvme_pool()
                n_w = min(16, len(runs))
                step = (len(runs) + n_w - 1) // n_w

                def _wht_worker(start_ri: int, sub_runs: list[tuple[int, int, int, int]]) -> int:
                    rb_sum = 0
                    for off_i, (_, _, bl, bh) in enumerate(sub_runs):
                        raw, rb = self._pread_blk_range_plain(bl, bh - bl)
                        raw_parts[start_ri + off_i] = raw
                        rb_sum += rb
                    return rb_sum

                futs = [pool.submit(_wht_worker, w, runs[w : w + step]) for w in range(0, len(runs), step)]
                concurrent.futures.wait(futs)
                read_bytes = sum(f.result() for f in futs)
            return self._decode_disk_blocks_raw(b"".join(raw_parts), nb), read_bytes

        out = np.empty((nb,), dtype=self._blk_dtype)

        if len(runs) <= 4:
            read_bytes = 0
            for os0, os1, bl, bh in runs:
                cnt = bh - bl
                raw, rb = self._pread_blk_range_plain(bl, cnt)
                read_bytes += rb
                out[os0:os1] = self._decode_disk_blocks_raw(raw, cnt)
            return out, read_bytes

        pool = _get_nvme_pool()
        n_w = min(16, len(runs))
        step = (len(runs) + n_w - 1) // n_w

        def _worker(sub_runs: list[tuple[int, int, int, int]]) -> int:
            rb_sum = 0
            for os0, os1, bl, bh in sub_runs:
                cnt = bh - bl
                raw, rb = self._pread_blk_range_plain(bl, cnt)
                rb_sum += rb
                out[os0:os1] = self._decode_disk_blocks_raw(raw, cnt)
            return rb_sum

        futs = [pool.submit(_worker, runs[w : w + step]) for w in range(0, len(runs), step)]
        concurrent.futures.wait(futs)
        read_bytes = sum(f.result() for f in futs)
        return out, read_bytes

    def _read_blocks_disk(self, blk_ids: np.ndarray) -> np.ndarray:
        """Read a sorted 1D array of unique block IDs from NVMe using coalesced/QD=16 pread runs."""
        out, _ = self._read_blocks_disk_counted(blk_ids)
        return out

    def append_evicted(
        self,
        k_i8: np.ndarray,    # (M, D) int8
        v_i8: np.ndarray,    # (M, D) int8
        ks_f16: np.ndarray,  # (M,) or (M, 1) float16
        vs_f16: np.ndarray,  # (M,) or (M, 1) float16
        pos_i32: np.ndarray, # (M,) int32
    ) -> None:
        m = int(k_i8.shape[0])
        if m == 0:
            return
        ks_1 = ks_f16.reshape(-1)
        vs_1 = vs_f16.reshape(-1)
        p_arr = np.asarray(pos_i32, dtype=np.int32).reshape(-1)
        old_n = self.n_tok
        was_chrono = self._sorted

        if self._sorted:
            if int(p_arr[0]) <= self._last_pos or (m > 1 and bool(np.any(p_arr[1:] <= p_arr[:-1]))):
                self._sorted = False
            else:
                self._last_pos = int(p_arr[-1])

        if not self.is_disk:
            self._ensure_cap(self.n_tok + m)
            s0, s1 = self.n_tok, self.n_tok + m
            self._k[s0:s1] = k_i8
            self._v[s0:s1] = v_i8
            self._ks[s0:s1] = ks_1
            self._vs[s0:s1] = vs_1
            self._pos[s0:s1] = p_arr
            self.n_tok = s1
            if not self._sorted:
                self._uo_sorted_dirty = True
            return

        # If disk archive just transitioned from chronological to unordered, seed (pos, row) index
        if not self._sorted:
            if was_chrono and old_n > 0:
                self._rebuild_uo_index_all()
            self._ensure_uo_cap(old_n + m)
            self._uo_pos[old_n : old_n + m] = p_arr
            self._uo_row[old_n : old_n + m] = np.arange(old_n, old_n + m, dtype=np.int32)
            self._uo_n = old_n + m
            self._uo_sorted_dirty = True

        # NVMe Direct-I/O append: combine < B staging tail + incoming chunk, flush full B-token blocks!
        B = self.box_block_size
        if self._tail_n > 0:
            tn = self._tail_n
            k_all = np.concatenate([self._tail_k[:tn], k_i8], axis=0)
            v_all = np.concatenate([self._tail_v[:tn], v_i8], axis=0)
            ks_all = np.concatenate([self._tail_ks[:tn], ks_1], axis=0)
            vs_all = np.concatenate([self._tail_vs[:tn], vs_1], axis=0)
            p_all = np.concatenate([self._tail_pos[:tn], p_arr], axis=0)
        else:
            k_all, v_all, ks_all, vs_all, p_all = k_i8, v_i8, ks_1, vs_1, p_arr

        tot = int(k_all.shape[0])
        nb = tot // B
        rem = tot % B
        if nb > 0:
            n_fl = nb * B
            self._write_blocks_disk(
                k_all[:n_fl].reshape(nb, B, self.d_h),
                v_all[:n_fl].reshape(nb, B, self.d_h),
                ks_all[:n_fl].reshape(nb, B),
                vs_all[:n_fl].reshape(nb, B),
                p_all[:n_fl].reshape(nb, B),
            )
            if rem > 0:
                self._tail_k[:rem] = k_all[n_fl:]
                self._tail_v[:rem] = v_all[n_fl:]
                self._tail_ks[:rem] = ks_all[n_fl:]
                self._tail_vs[:rem] = vs_all[n_fl:]
                self._tail_pos[:rem] = p_all[n_fl:]
        elif rem > 0:
            self._tail_k[:rem] = k_all
            self._tail_v[:rem] = v_all
            self._tail_ks[:rem] = ks_all
            self._tail_vs[:rem] = vs_all
            self._tail_pos[:rem] = p_all
        self._tail_n = rem
        self.n_tok = self._n_blocks * B + self._tail_n

    def truncate(self, n: int) -> None:
        """Roll back archive length to `n` tokens (used for read-only multi-probe snapshots)."""
        n = max(0, min(int(n), self.n_tok))
        if n == self.n_tok:
            return
        if not self.is_disk:
            self.n_tok = n
            if self._moment_n_blocks > 0:
                self._moment_n_blocks = min(self._moment_n_blocks, n // self.box_block_size)
            if n == 0:
                self._sorted = True
                self._last_pos = -1
                self._uo_n = 0
                self._uo_sorted_dirty = False
            elif self._sorted:
                self._last_pos = int(self._pos[n - 1])
            else:
                p_pref = self._pos[:n]
                if n <= 1 or bool(np.all(p_pref[1:] > p_pref[:-1])):
                    self._sorted = True
                    self._last_pos = int(p_pref[-1])
                    self._uo_n = 0
                    self._uo_sorted_dirty = False
                else:
                    self._uo_n = 0
                    self._uo_sorted_dirty = True
            return

        B = self.box_block_size
        new_nb = n // B
        new_rem = n % B
        if new_nb < self._n_blocks and new_rem > 0:
            blk = self._read_blocks_disk(np.array([new_nb], dtype=np.int32))[0]
            self._tail_k[:new_rem] = blk["k"][:new_rem]
            self._tail_v[:new_rem] = blk["v"][:new_rem]
            self._tail_ks[:new_rem] = blk["ks"][:new_rem]
            self._tail_vs[:new_rem] = blk["vs"][:new_rem]
            self._tail_pos[:new_rem] = blk["pos"][:new_rem]
        old_nb = self._n_blocks
        self._n_blocks = new_nb
        if self._moment_n_blocks > new_nb:
            self._moment_n_blocks = new_nb
        self._tail_n = new_rem
        self.n_tok = n
        if new_nb < old_nb:
            if not self._base_readonly and self._layer_cipher is not None:
                self._layer_cipher.bump_epoch("blk", from_idx=new_nb)
                self._layer_cipher.bump_epoch("box", from_idx=new_nb)
            elif self._base_readonly and self._delta_layer_cipher is not None:
                self._delta_layer_cipher.bump_epoch("blk", from_idx=new_nb)
                self._delta_layer_cipher.bump_epoch("box", from_idx=new_nb)
        if not self._base_readonly:
            if getattr(self, "_owns_fds", True) and self._blk_slot is not None and self._box_slot is not None and new_nb < old_nb:
                try:
                    with _L4_FD_POOL.lease(self._blk_slot) as bfd:
                        os.ftruncate(bfd, self._n_blocks * self._disk_blk_bytes)
                    with _L4_FD_POOL.lease(self._box_slot) as xfd:
                        os.ftruncate(xfd, self._n_blocks * self._disk_box_bytes)
                except Exception:
                    pass
        else:
            if self._n_blocks < self._base_n_blocks:
                self._base_n_blocks = self._n_blocks
            delta_nb = max(0, self._n_blocks - self._base_n_blocks)
            if self._delta_blk_slot is not None and self._delta_box_slot is not None:
                try:
                    with _L4_FD_POOL.lease(self._delta_blk_slot) as dfd:
                        os.ftruncate(dfd, delta_nb * self._disk_blk_bytes)
                    with _L4_FD_POOL.lease(self._delta_box_slot) as dxfd:
                        os.ftruncate(dxfd, delta_nb * self._disk_box_bytes)
                except Exception:
                    pass

        if n == 0:
            self._sorted = True
            self._last_pos = -1
            self._wht_mu_k = None
            self._wht_mu_v = None
            self._uo_pos = None
            self._uo_row = None
            self._uo_cap = 0
            self._uo_n = 0
            self._uo_sorted_dirty = False
        elif not self._sorted:
            if self._uo_pos is not None and self._uo_row is not None:
                keep = self._uo_row[: self._uo_n] < n
                kn = int(keep.sum())
                self._uo_pos[:kn] = self._uo_pos[: self._uo_n][keep]
                self._uo_row[:kn] = self._uo_row[: self._uo_n][keep]
                self._uo_n = kn
                self._uo_sorted_dirty = True
        else:
            if new_rem > 0:
                self._last_pos = int(self._tail_pos[new_rem - 1])
            elif new_nb > 0:
                blk = self._read_blocks_disk(np.array([new_nb - 1], dtype=np.int32))[0]
                self._last_pos = int(blk["pos"][-1])
            else:
                self._last_pos = -1

    def _expand_rows_ram(
        self,
        cand_rows: np.ndarray,  # 1D int32 arrival row indices
        expand_lo: int,
        expand_hi: int,
    ) -> np.ndarray:
        """Expand RAM archive hits by document position (`pos + delta`) without mutating arrival order."""
        if cand_rows.size == 0 or expand_lo > expand_hi:
            return np.empty((0,), dtype=np.int32)
        u_rows = np.unique(cand_rows).astype(np.int32)
        if expand_lo == 0 and expand_hi == 0:
            return u_rows

        cand_pos = self._pos[u_rows]
        offsets = np.arange(expand_lo, expand_hi + 1, dtype=np.int32)[None, :]
        target_pos = np.unique((cand_pos[:, None] + offsets).reshape(-1))
        if self._sorted:
            up = self._pos[: self.n_tok]
            if up.size == 0:
                return np.empty((0,), dtype=np.int32)
            idx = np.searchsorted(up, target_pos)
            idx_safe = np.minimum(idx, up.size - 1)
            matched = (idx < up.size) & (up[idx_safe] == target_pos)
            exp_rows = idx_safe[matched].astype(np.int32)
        else:
            self._ensure_uo_sorted()
            up = self._uo_pos[: self.n_tok]
            ur = self._uo_row[: self.n_tok]
            if up.size == 0:
                return np.empty((0,), dtype=np.int32)
            idx = np.searchsorted(up, target_pos)
            idx_safe = np.minimum(idx, up.size - 1)
            matched = (idx < up.size) & (up[idx_safe] == target_pos)
            exp_rows = ur[idx_safe[matched]].astype(np.int32)
        if expand_lo <= 0 <= expand_hi:
            exp_rows = np.concatenate([exp_rows, u_rows])
        return np.unique(exp_rows).astype(np.int32)

    def _select_candidate_blocks_per_row_disk(
        self,
        qg_rot: np.ndarray,  # (N_Q, D) float32
        top_blocks_per_q: int,
        chunk_blocks: int = 16384,
        q_batch: int = 256,
    ) -> tuple[np.ndarray, Optional[np.ndarray], int]:
        """Stage 1 in FP32: returns (union_blocks, per_row_blocks_or_None, box_bytes_read).

        Dual-Channel Sound Box-Bound U Midpoint-Centroid pruning over NVMe .box file:
          - Channel A (Sound FP32 Upper Bound):
              b_scale * (q+ @ bmax + q- @ bmin) + c_D * ||q||_2 * ||max(|bmin|, |bmax|)||_2 * b_scale
          - Channel B (Box Midpoint Centroid): b_scale * (q @ ((bmin + bmax) / 2)^T)
        """
        nb = self._n_blocks
        nq = int(qg_rot.shape[0])
        if nb == 0:
            empty = np.empty((0,), dtype=np.int32)
            return empty, np.empty((nq, 0), dtype=np.int32), 0
        if top_blocks_per_q <= 0 or nb <= top_blocks_per_q:
            all_b = np.arange(nb, dtype=np.int32)
            return all_b, None, 0

        half = mx.array(0.5, dtype=mx.float32)
        c_d = float((self.d_h + 4) * (2.0 ** -22))
        q_np_all = np.asarray(qg_rot, dtype=np.float32)
        q_l2_all = np.linalg.norm(q_np_all, axis=-1)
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
            boxes = np.frombuffer(raw, dtype=self._box_dtype, count=cnt)
            bmin_np = boxes["bmin"].astype(np.float32)
            bmax_np = boxes["bmax"].astype(np.float32)
            bs_np = boxes["bscale"].astype(np.float32)
            k_box_max_l2_s = np.linalg.norm(np.maximum(np.abs(bmin_np), np.abs(bmax_np)), axis=-1) * bs_np
            bmin_mx = mx.array(bmin_np)
            bmax_mx = mx.array(bmax_np)
            bs_mx = mx.array(bs_np)
            k_l2_s_mx = mx.array(k_box_max_l2_s, dtype=mx.float32)
            bmid_mx = (bmin_mx + bmax_mx) * half

            ku_c = min(k_ub, cnt)
            km_c = min(k_mid, cnt)
            c_uv, c_ui, c_mv, c_mi = [], [], [], []
            for q0 in range(0, nq, q_batch):
                q1 = min(q0 + q_batch, nq)
                q_mx = mx.array(q_np_all[q0:q1], dtype=mx.float32)
                q_l2_mx = mx.array(q_l2_all[q0:q1], dtype=mx.float32)
                q_pos = mx.maximum(q_mx, 0.0)
                q_neg = mx.minimum(q_mx, 0.0)

                # Channel A: Sound FP32 upper bound with Higham Cauchy-Schwarz rounding margin
                ub = (
                    (mx.matmul(q_pos, bmax_mx.T) + mx.matmul(q_neg, bmin_mx.T)) * bs_mx[None, :]
                    + c_d * (q_l2_mx[:, None] * k_l2_s_mx[None, :])
                )
                # Channel B: Box midpoint semantic centroid (zero extra disk bytes!)
                mid = mx.matmul(q_mx, bmid_mx.T) * bs_mx[None, :]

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
                c_uv.append(np.array(vu))
                c_ui.append(np.array(iu, dtype=np.int32) + b0)
                c_mv.append(np.array(vm))
                c_mi.append(np.array(im, dtype=np.int32) + b0)

            top_ub_v.append(c_uv[0] if len(c_uv) == 1 else np.concatenate(c_uv, axis=0))
            top_ub_i.append(c_ui[0] if len(c_ui) == 1 else np.concatenate(c_ui, axis=0))
            top_md_v.append(c_mv[0] if len(c_mv) == 1 else np.concatenate(c_mv, axis=0))
            top_md_i.append(c_mi[0] if len(c_mi) == 1 else np.concatenate(c_mi, axis=0))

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
        qg_rot: np.ndarray,  # (N_Q, D) float32
        top_blocks_per_q: int,
        chunk_blocks: int = 16384,
    ) -> np.ndarray:
        """Stage 1: Sound FP32 Dual-Channel Box-Bound U Midpoint-Centroid pruning over NVMe .box file."""
        union_blks, _, box_bytes = self._select_candidate_blocks_per_row_disk(
            qg_rot, top_blocks_per_q=top_blocks_per_q, chunk_blocks=chunk_blocks
        )
        self.last_pread_box_bytes = box_bytes
        return union_blks

    def _compute_all_ub_disk(
        self,
        qg_rot: np.ndarray,  # (N_Q, D) float32
        chunk_blocks: int = 16384,
    ) -> tuple[np.ndarray, int]:
        """Compute IEEE-754-sound FP32 upper bounds (N_Q, nb) with Higham rounding margin for every block on NVMe."""
        nb = self._n_blocks
        nq = int(qg_rot.shape[0])
        if nb == 0:
            return np.empty((nq, 0), dtype=np.float32), 0
        q_np = np.asarray(qg_rot, dtype=np.float32)
        q_l2 = np.linalg.norm(q_np, axis=-1)
        c_d = np.float32((self.d_h + 4) * (2.0 ** -22))
        q_mx = mx.array(q_np, dtype=mx.float32)
        q_pos = mx.maximum(q_mx, 0.0)
        q_neg = mx.minimum(q_mx, 0.0)
        xsz = self._disk_box_bytes
        ub_all = np.empty((nq, nb), dtype=np.float32)
        box_bytes_read = 0
        for b0 in range(0, nb, chunk_blocks):
            b1 = min(b0 + chunk_blocks, nb)
            cnt = b1 - b0
            raw, rb = self._pread_box_range_plain(b0, cnt)
            box_bytes_read += rb
            boxes = np.frombuffer(raw, dtype=self._box_dtype, count=cnt)
            bmin_np = boxes["bmin"].astype(np.float32)
            bmax_np = boxes["bmax"].astype(np.float32)
            bs_np = boxes["bscale"].astype(np.float32)
            bmin_mx = mx.array(bmin_np)
            bmax_mx = mx.array(bmax_np)
            bs_mx = mx.array(bs_np)
            ub = (mx.matmul(q_pos, bmax_mx.T) + mx.matmul(q_neg, bmin_mx.T)) * bs_mx[None, :]
            mx.eval(ub)
            k_box_max_l2 = np.linalg.norm(np.maximum(np.abs(bmin_np), np.abs(bmax_np)), axis=-1)
            margin = c_d * (q_l2[:, None] * (k_box_max_l2 * bs_np)[None, :])
            ub_all[:, b0:b1] = np.array(ub, dtype=np.float32) + margin
        return ub_all, box_bytes_read

    def _gather_indices_disk_counted(
        self,
        sel_idx: np.ndarray,                     # sorted unique global token indices in [0, n_tok)
        cached_blks: Optional[dict[int, np.ndarray]] = None,
    ) -> tuple[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray], int]:
        B = self.box_block_size
        n_disk_tok = self._n_blocks * B
        disk_mask = sel_idx < n_disk_tok
        disk_idx = sel_idx[disk_mask]
        tail_idx = sel_idx[~disk_mask] - n_disk_tok

        k_l, v_l, ks_l, vs_l, p_l = [], [], [], [], []
        miss_bytes = 0
        if disk_idx.size > 0:
            need_blks = np.unique(disk_idx // B).astype(np.int32)
            cache = {} if cached_blks is None else cached_blks
            miss = np.array([b for b in need_blks if int(b) not in cache], dtype=np.int32)
            if miss.size > 0:
                fetched, miss_bytes = self._read_blocks_disk_counted(miss)
                for i, b in enumerate(miss.tolist()):
                    cache[b] = fetched[i]
            # Vectorized gather per block
            blk_ids = disk_idx // B
            tok_offs = disk_idx % B
            m_d = disk_idx.size
            kd = np.empty((m_d, self.d_h), dtype=np.int8)
            vd = np.empty((m_d, self.d_h), dtype=np.int8)
            ksd = np.empty((m_d,), dtype=np.float16)
            vsd = np.empty((m_d,), dtype=np.float16)
            pd = np.empty((m_d,), dtype=np.int32)
            # Group contiguous indices belonging to the same block
            pos_ptr = 0
            for b in need_blks.tolist():
                rec = cache[b]
                end = pos_ptr
                while end < m_d and int(blk_ids[end]) == b:
                    end += 1
                offs = tok_offs[pos_ptr:end]
                kd[pos_ptr:end] = rec["k"][offs]
                vd[pos_ptr:end] = rec["v"][offs]
                ksd[pos_ptr:end] = rec["ks"][offs]
                vsd[pos_ptr:end] = rec["vs"][offs]
                pd[pos_ptr:end] = rec["pos"][offs]
                pos_ptr = end
            k_l.append(kd); v_l.append(vd); ks_l.append(ksd); vs_l.append(vsd); p_l.append(pd)

        if tail_idx.size > 0:
            k_l.append(self._tail_k[tail_idx])
            v_l.append(self._tail_v[tail_idx])
            ks_l.append(self._tail_ks[tail_idx])
            vs_l.append(self._tail_vs[tail_idx])
            p_l.append(self._tail_pos[tail_idx])

        if len(k_l) == 0:
            empty_res = (
                np.empty((0, self.d_h), dtype=np.int8),
                np.empty((0, self.d_h), dtype=np.int8),
                np.empty((0,), dtype=np.float16),
                np.empty((0,), dtype=np.float16),
                np.empty((0,), dtype=np.int32),
            )
            return empty_res, miss_bytes
        if len(k_l) == 1:
            return (k_l[0], v_l[0], ks_l[0], vs_l[0], p_l[0]), miss_bytes
        return (
            np.concatenate(k_l, axis=0),
            np.concatenate(v_l, axis=0),
            np.concatenate(ks_l, axis=0),
            np.concatenate(vs_l, axis=0),
            np.concatenate(p_l, axis=0),
        ), miss_bytes

    def _gather_indices_disk(
        self,
        sel_idx: np.ndarray,
        cached_blks: Optional[dict[int, np.ndarray]] = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        res, _ = self._gather_indices_disk_counted(sel_idx, cached_blks=cached_blks)
        return res

    def _expand_rows_disk(
        self,
        cand_rows: np.ndarray,  # 1D int32 archive row indices
        expand_lo: int,
        expand_hi: int,
        blk_cache: dict[int, np.ndarray],
    ) -> tuple[np.ndarray, int]:
        """Expand archive row hits by document position (`pos + delta`) in both ordered & unordered disk modes.

        Returns `(expanded_rows, extra_read_bytes)` where any blocks loaded to inspect neighbor
        positions are cached into `blk_cache` and counted in `extra_read_bytes`.
        """
        if cand_rows.size == 0 or expand_lo > expand_hi:
            return np.empty((0,), dtype=np.int32), 0
        u_rows = np.unique(cand_rows).astype(np.int32)
        if expand_lo == 0 and expand_hi == 0:
            return u_rows, 0

        B = self.box_block_size
        n_disk_tok = self._n_blocks * B
        read_bytes = 0

        # Ensure all blocks containing u_rows are present in blk_cache
        miss_hit_blks = sorted({int(r // B) for r in u_rows.tolist() if r < n_disk_tok and (int(r // B) not in blk_cache)})
        if miss_hit_blks:
            mb_arr = np.array(miss_hit_blks, dtype=np.int32)
            fetched, rb = self._read_blocks_disk_counted(mb_arr)
            read_bytes += rb
            for i, b in enumerate(miss_hit_blks):
                blk_cache[b] = fetched[i]

        def _row_pos_cached(row_idx: int) -> Optional[int]:
            if row_idx < n_disk_tok:
                rec = blk_cache.get(row_idx // B)
                if rec is None:
                    return None
                return int(rec["pos"][row_idx % B])
            return int(self._tail_pos[row_idx - n_disk_tok])

        cand_pos = np.empty((u_rows.size,), dtype=np.int32)
        for i, r in enumerate(u_rows.tolist()):
            p_val = _row_pos_cached(r)
            assert p_val is not None
            cand_pos[i] = p_val

        offsets = np.arange(expand_lo, expand_hi + 1, dtype=np.int32)[None, :]
        target_pos = np.unique((cand_pos[:, None] + offsets).reshape(-1))

        if self._sorted:
            # Strictly increasing pos: any row with pos in [p + expand_lo, p + expand_hi]
            # lies within row window [r + expand_lo, r + expand_hi] (or strictly one side).
            n = self.n_tok
            check_rows: set[int] = set()
            if expand_lo <= 0 <= expand_hi:
                check_rows.update(u_rows.tolist())
            for r, p in zip(u_rows.tolist(), cand_pos.tolist()):
                if expand_lo < 0:
                    lo_j = max(0, r + expand_lo)
                    p_lo = p + expand_lo
                    for j in range(r - 1, lo_j - 1, -1):
                        pj = _row_pos_cached(j)
                        if pj is not None:
                            if pj < p_lo:
                                break
                            if pj <= p + expand_hi:
                                check_rows.add(j)
                        else:
                            check_rows.add(j)
                if expand_hi > 0:
                    hi_j = min(n - 1, r + expand_hi)
                    p_hi = p + expand_hi
                    for j in range(r + 1, hi_j + 1):
                        pj = _row_pos_cached(j)
                        if pj is not None:
                            if pj > p_hi:
                                break
                            if pj >= p + expand_lo:
                                check_rows.add(j)
                        else:
                            check_rows.add(j)
            if not check_rows:
                return np.empty((0,), dtype=np.int32), read_bytes
            cand_check = np.array(sorted(check_rows), dtype=np.int32)
            miss_nb = sorted({int(j // B) for j in cand_check.tolist() if j < n_disk_tok and (int(j // B) not in blk_cache)})
            if miss_nb:
                mb_arr = np.array(miss_nb, dtype=np.int32)
                fetched, rb = self._read_blocks_disk_counted(mb_arr)
                read_bytes += rb
                for i, b in enumerate(miss_nb):
                    blk_cache[b] = fetched[i]
            check_pos = np.array([_row_pos_cached(int(j)) for j in cand_check.tolist()], dtype=np.int32)
            t_idx = np.searchsorted(target_pos, check_pos)
            t_safe = np.minimum(t_idx, target_pos.size - 1)
            matched = (t_idx < target_pos.size) & (target_pos[t_safe] == check_pos)
            exp_rows = cand_check[matched]
            if expand_lo <= 0 <= expand_hi:
                exp_rows = np.concatenate([exp_rows, u_rows])
            return np.unique(exp_rows).astype(np.int32), read_bytes

        # Unordered disk archive: map target document positions -> rows via lazy sorted (pos, row) index
        self._ensure_uo_sorted()
        up = self._uo_pos[: self.n_tok]
        ur = self._uo_row[: self.n_tok]
        if up.size == 0:
            return np.empty((0,), dtype=np.int32), read_bytes
        idx = np.searchsorted(up, target_pos)
        idx_safe = np.minimum(idx, up.size - 1)
        matched = (idx < up.size) & (up[idx_safe] == target_pos)
        exp_rows = ur[idx_safe[matched]]
        if expand_lo <= 0 <= expand_hi:
            exp_rows = np.concatenate([exp_rows, u_rows])
        return np.unique(exp_rows).astype(np.int32), read_bytes

    def _query_certified_bnb_disk(
        self,
        qg_rot: np.ndarray,  # (N_Q, D) float32
        k_per_q: int,
        expand_lo: int,
        expand_hi: int,
        max_blocks: Optional[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Certified branch-and-bound top-k search in sound FP32 over NVMe blocks."""
        n = self.n_tok
        B = self.box_block_size
        nb = self._n_blocks
        nq = int(qg_rot.shape[0])
        k_eff = min(k_per_q, n)

        ub_all, box_bytes = self._compute_all_ub_disk(qg_rot)
        self.last_pread_box_bytes = box_bytes
        # Order non-finite UB blocks FIRST so NaN/+inf can never be hidden behind finite blocks and pruned!
        ub_sort_key = np.where(np.isfinite(ub_all), ub_all, np.inf)
        order_q = np.argsort(-ub_sort_key, axis=1).astype(np.int32)  # (N_Q, nb)
        ptr = np.zeros((nq,), dtype=np.int32)
        visited = np.zeros((nb,), dtype=bool)
        blk_cache: dict[int, np.ndarray] = {}
        cap = nb if max_blocks is None else max(1, min(nb, int(max_blocks)))
        batch_b = max(1, self.box_top_blocks if self.box_top_blocks > 0 else 64)

        q_mx = mx.array(qg_rot, dtype=mx.float32)

        # Running exact top-k_eff scores & global indices per query (seeded with RAM tail if present)
        best_v = np.full((nq, k_eff), -np.inf, dtype=np.float32)
        best_i = np.full((nq, k_eff), -1, dtype=np.int32)
        n_scored = 0

        def _update_topk(k_new: np.ndarray, ks_new: np.ndarray, gidx_new: np.ndarray) -> None:
            nonlocal best_v, best_i, n_scored
            m_new = int(k_new.shape[0])
            if m_new == 0:
                return
            k_blk = mx.array(k_new).astype(mx.float32)
            ks_blk = mx.array(ks_new).astype(mx.float32)
            lg = mx.matmul(q_mx, k_blk.T) * ks_blk[None, :]
            mx.eval(lg)
            sc_new = np.array(lg, dtype=np.float32)
            idx_new = np.broadcast_to(gidx_new[None, :], (nq, m_new))
            comb_v = np.concatenate([best_v, sc_new], axis=1)
            comb_i = np.concatenate([best_i, idx_new], axis=1)
            part = np.argpartition(-comb_v, k_eff - 1, axis=1)[:, :k_eff]
            best_v = np.take_along_axis(comb_v, part, axis=1)
            best_i = np.take_along_axis(comb_i, part, axis=1)
            n_scored += m_new

        if self._tail_n > 0:
            tn = self._tail_n
            _update_topk(
                self._tail_k[:tn],
                self._tail_ks[:tn],
                np.arange(self._n_blocks * B, n, dtype=np.int32),
            )

        cand_bytes = 0
        n_visited = 0
        is_certified = False

        while True:
            tau_q = best_v.min(axis=1)  # (N_Q,) exact k-th best score per query
            uncertified_qs: list[int] = []
            for qi in range(nq):
                p = int(ptr[qi])
                while p < nb and visited[order_q[qi, p]]:
                    p += 1
                ptr[qi] = p
                if p < nb:
                    ub_val = float(ub_all[qi, order_q[qi, p]])
                    if n_scored < k_eff or (not np.isfinite(ub_val)) or (ub_val >= float(tau_q[qi])):
                        uncertified_qs.append(qi)

            if not uncertified_qs:
                is_certified = True
                break
            if n_visited >= cap:
                is_certified = False
                break

            rem_cap = cap - n_visited
            want = min(batch_b, rem_cap)
            picked: list[int] = []
            picked_set: set[int] = set()
            # Round-robin highest-UB unvisited blocks across all uncertified queries
            scan_pos = {qi: int(ptr[qi]) for qi in uncertified_qs}
            while len(picked) < want:
                progressed = False
                for qi in uncertified_qs:
                    sp = scan_pos[qi]
                    while sp < nb:
                        b = int(order_q[qi, sp])
                        sp += 1
                        if not visited[b] and b not in picked_set:
                            picked.append(b)
                            picked_set.add(b)
                            progressed = True
                            break
                    scan_pos[qi] = sp
                    if len(picked) >= want:
                        break
                if not progressed:
                    break

            if not picked:
                is_certified = True
                break

            batch_ids = np.sort(np.array(picked, dtype=np.int32))
            blks_data, rb = self._read_blocks_disk_counted(batch_ids)
            cand_bytes += rb
            for i, b in enumerate(batch_ids.tolist()):
                blk_cache[b] = blks_data[i]
                visited[b] = True
            n_visited += int(batch_ids.size)

            gidx_b = (batch_ids[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1)
            _update_topk(
                blks_data["k"].reshape(-1, self.d_h),
                blks_data["ks"].reshape(-1),
                gidx_b,
            )

        cand = best_i[best_i >= 0].reshape(-1).astype(np.int32)
        sel, exp_bytes = self._expand_rows_disk(cand, expand_lo, expand_hi, blk_cache)
        res, gather_bytes = self._gather_indices_disk_counted(sel, cached_blks=blk_cache)
        span_bytes = exp_bytes + gather_bytes
        if not self._sorted and res[4].size > 1:
            ord_p = np.argsort(res[4], kind="mergesort")
            res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]

        self.last_pread_cand_bytes = cand_bytes
        self.last_pread_span_bytes = span_bytes
        self.last_pread_total_bytes = self.last_pread_box_bytes + cand_bytes + span_bytes
        self.last_query_stats = {
            "certified": bool(is_certified),
            "blocks_total": int(nb),
            "blocks_visited": int(n_visited),
            "max_blocks": int(cap),
            "pread_box_bytes": self.last_pread_box_bytes,
            "pread_cand_bytes": self.last_pread_cand_bytes,
            "pread_span_bytes": self.last_pread_span_bytes,
            "pread_total_bytes": self.last_pread_total_bytes,
        }
        return res

    def _query_per_head_topk_union_disk(
        self,
        qg_rot: np.ndarray,
        k_per_q: int,
        expand_lo: int,
        expand_hi: int,
        chunk_toks: int,
        *,
        certified: bool = False,
        max_blocks: Optional[int] = None,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        self.last_pread_box_bytes = 0
        self.last_pread_cand_bytes = 0
        self.last_pread_span_bytes = 0
        self.last_pread_total_bytes = 0

        n = self.n_tok
        B = self.box_block_size
        if n <= k_per_q:
            res, cand_b = self._gather_indices_disk_counted(np.arange(n, dtype=np.int32))
            if not self._sorted and res[4].size > 1:
                ord_p = np.argsort(res[4], kind="mergesort")
                res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
            self.last_pread_cand_bytes = cand_b
            self.last_pread_total_bytes = cand_b
            self.last_query_stats = {
                "certified": True,
                "blocks_total": int(self._n_blocks),
                "blocks_visited": int(self._n_blocks),
                "max_blocks": int(self._n_blocks),
                "pread_box_bytes": 0,
                "pread_cand_bytes": cand_b,
                "pread_span_bytes": 0,
                "pread_total_bytes": cand_b,
            }
            return res

        if certified:
            return self._query_certified_bnb_disk(qg_rot, k_per_q, expand_lo, expand_hi, max_blocks)

        top_b = max(self.box_top_blocks, 2 * k_per_q) if self.box_top_blocks > 0 else 0
        if max_blocks is not None and max_blocks > 0:
            top_b = min(top_b, int(max_blocks)) if top_b > 0 else int(max_blocks)
        cand_blks, _, box_bytes = self._select_candidate_blocks_per_row_disk(qg_rot, top_blocks_per_q=top_b)
        self.last_pread_box_bytes = box_bytes
        blks_data, cand_bytes = self._read_blocks_disk_counted(cand_blks)
        self.last_pread_cand_bytes = cand_bytes
        blk_cache: dict[int, np.ndarray] = {int(b): blks_data[i] for i, b in enumerate(cand_blks.tolist())}

        # Assemble exact int8 keys from candidate blocks + <B RAM tail
        n_cand_disk = int(cand_blks.size) * B
        k_parts, ks_parts, gidx_parts = [], [], []
        if n_cand_disk > 0:
            k_parts.append(blks_data["k"].reshape(-1, self.d_h))
            ks_parts.append(blks_data["ks"].reshape(-1))
            gidx_parts.append((cand_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1))
        if self._tail_n > 0:
            tn = self._tail_n
            k_parts.append(self._tail_k[:tn])
            ks_parts.append(self._tail_ks[:tn])
            gidx_parts.append(np.arange(self._n_blocks * B, n, dtype=np.int32))

        k_cand = k_parts[0] if len(k_parts) == 1 else np.concatenate(k_parts, axis=0)
        ks_cand = ks_parts[0] if len(ks_parts) == 1 else np.concatenate(ks_parts, axis=0)
        gidx_cand = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
        nc = int(k_cand.shape[0])

        q_mx = mx.array(qg_rot, dtype=mx.float32)
        top_vals: list[np.ndarray] = []
        top_idxs: list[np.ndarray] = []
        for s0 in range(0, nc, chunk_toks):
            s1 = min(s0 + chunk_toks, nc)
            k_blk = mx.array(k_cand[s0:s1]).astype(mx.float32)
            ks_blk = mx.array(ks_cand[s0:s1]).astype(mx.float32)
            lg = mx.matmul(q_mx, k_blk.T) * ks_blk[None, :]
            k_c = min(k_per_q, s1 - s0)
            if k_c >= s1 - s0:
                idx_c = mx.broadcast_to(mx.arange(s1 - s0, dtype=mx.int32)[None, :], lg.shape)
                val_c = lg
            else:
                idx_c = mx.argpartition(-lg, k_c - 1, axis=1)[:, :k_c]
                val_c = mx.take_along_axis(lg, idx_c, axis=1)
            mx.eval(idx_c, val_c)
            top_vals.append(np.array(val_c))
            top_idxs.append(gidx_cand[np.array(idx_c, dtype=np.int32) + s0])

        if len(top_vals) == 1:
            cand = top_idxs[0].reshape(-1)
        else:
            all_v = np.concatenate(top_vals, axis=1)
            all_i = np.concatenate(top_idxs, axis=1)
            k_f = min(k_per_q, all_v.shape[1])
            part = np.argpartition(-all_v, k_f - 1, axis=1)[:, :k_f]
            cand = np.take_along_axis(all_i, part, axis=1).reshape(-1)

        sel, exp_bytes = self._expand_rows_disk(cand.astype(np.int32), expand_lo, expand_hi, blk_cache)
        res, gather_bytes = self._gather_indices_disk_counted(sel, cached_blks=blk_cache)
        span_bytes = exp_bytes + gather_bytes
        if not self._sorted and res[4].size > 1:
            ord_p = np.argsort(res[4], kind="mergesort")
            res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]

        self.last_pread_span_bytes = span_bytes
        self.last_pread_total_bytes = box_bytes + cand_bytes + span_bytes
        self.last_query_stats = {
            "certified": bool(self._n_blocks == 0 or cand_blks.size >= self._n_blocks),
            "blocks_total": int(self._n_blocks),
            "blocks_visited": int(cand_blks.size),
            "max_blocks": int(max_blocks) if max_blocks is not None else int(self._n_blocks),
            "pread_box_bytes": self.last_pread_box_bytes,
            "pread_cand_bytes": self.last_pread_cand_bytes,
            "pread_span_bytes": self.last_pread_span_bytes,
            "pread_total_bytes": self.last_pread_total_bytes,
        }
        return res

    def query_per_head_topk_union(
        self,
        qg_rot: np.ndarray,  # (N_Q, D) float32 — un-pooled (head, token) query vectors
        k_per_q: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        chunk_toks: int = 16384,
        *,
        certified: bool = False,
        max_blocks: Optional[int] = None,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Exact per-query-head top-k union + chronological span expansion (zero head/token starvation!)."""
        n = self.n_tok
        if n == 0 or k_per_q <= 0:
            return None
        if self.is_disk:
            return self._query_per_head_topk_union_disk(
                qg_rot, k_per_q, expand_lo, expand_hi, chunk_toks,
                certified=certified, max_blocks=max_blocks,
            )

        self.last_pread_box_bytes = 0
        self.last_pread_cand_bytes = 0
        self.last_pread_span_bytes = 0
        self.last_pread_total_bytes = 0
        self.last_query_stats = {
            "certified": True,
            "blocks_total": 0,
            "blocks_visited": 0,
            "max_blocks": 0,
            "pread_box_bytes": 0,
            "pread_cand_bytes": 0,
            "pread_span_bytes": 0,
            "pread_total_bytes": 0,
        }

        if n <= k_per_q:
            res = (self._k[:n], self._v[:n], self._ks[:n], self._vs[:n], self._pos[:n])
            if not self._sorted and n > 1:
                ord_p = np.argsort(res[4], kind="mergesort")
                res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
            return res

        q_mx = mx.array(qg_rot, dtype=mx.float32)  # (N_Q, D)
        top_vals: list[np.ndarray] = []
        top_idxs: list[np.ndarray] = []
        for s0 in range(0, n, chunk_toks):
            s1 = min(s0 + chunk_toks, n)
            k_blk = mx.array(self._k[s0:s1]).astype(mx.float32)
            ks_blk = mx.array(self._ks[s0:s1]).astype(mx.float32)
            lg = mx.matmul(q_mx, k_blk.T) * ks_blk[None, :]
            k_c = min(k_per_q, s1 - s0)
            if k_c >= s1 - s0:
                idx_c = mx.broadcast_to(mx.arange(s1 - s0, dtype=mx.int32)[None, :], lg.shape)
                val_c = lg
            else:
                idx_c = mx.argpartition(-lg, k_c - 1, axis=1)[:, :k_c]
                val_c = mx.take_along_axis(lg, idx_c, axis=1)
            mx.eval(idx_c, val_c)
            top_vals.append(np.array(val_c))
            top_idxs.append(np.array(idx_c, dtype=np.int32) + s0)

        if len(top_vals) == 1:
            cand = top_idxs[0].reshape(-1)
        else:
            all_v = np.concatenate(top_vals, axis=1)
            all_i = np.concatenate(top_idxs, axis=1)
            k_f = min(k_per_q, all_v.shape[1])
            part = np.argpartition(-all_v, k_f - 1, axis=1)[:, :k_f]
            cand = np.take_along_axis(all_i, part, axis=1).reshape(-1)

        sel = self._expand_rows_ram(cand.astype(np.int32), expand_lo, expand_hi)
        res = (self._k[sel], self._v[sel], self._ks[sel], self._vs[sel], self._pos[sel])
        if not self._sorted and res[4].size > 1:
            ord_p = np.argsort(res[4], kind="mergesort")
            res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
        return res

    def query_per_token_causal(
        self,
        qg_3d: np.ndarray,  # (N_REP, S, D) float32
        k_per_q: int = 32,
        expand_lo: int = -1,
        expand_hi: int = 4,
        chunk_toks: int = 16384,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Multi-token causal retrieval sharing NVMe reads while isolating each query token's candidates.

        Returns `(k, v, ks, vs, pos, mask)` where `mask` has shape `(S, K_union)` boolean and
        `mask[s, j]` is True iff token `j` was selected by any query token `0..s` (cumulative
        causal union: zero future leakage from `s+1..S-1`, while preserving multi-fact retrievals
        from earlier prompt tokens for both token `S-1` and subsequent `C == 1` decode caching).
        """
        n = self.n_tok
        if n == 0 or k_per_q <= 0 or qg_3d.shape[1] == 0:
            return None
        n_rep, S, D = int(qg_3d.shape[0]), int(qg_3d.shape[1]), int(qg_3d.shape[2])

        if S == 1:
            res = self.query_per_head_topk_union(
                qg_3d.reshape(n_rep, D), k_per_q=k_per_q, expand_lo=expand_lo, expand_hi=expand_hi, chunk_toks=chunk_toks
            )
            if res is None:
                return None
            return (*res, np.ones((1, int(res[0].shape[0])), dtype=bool))

        if n <= k_per_q:
            # All cold tokens returned unconditionally independent of future queries -> 100% causal
            if self.is_disk:
                self.last_pread_box_bytes = 0
                self.last_pread_span_bytes = 0
                res, cand_b = self._gather_indices_disk_counted(np.arange(n, dtype=np.int32))
                if not self._sorted and res[4].size > 1:
                    ord_p = np.argsort(res[4], kind="mergesort")
                    res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
                self.last_pread_cand_bytes = cand_b
                self.last_pread_total_bytes = cand_b
                return (*res, np.ones((S, int(res[0].shape[0])), dtype=bool))
            res = (self._k[:n], self._v[:n], self._ks[:n], self._vs[:n], self._pos[:n])
            if not self._sorted and n > 1:
                ord_p = np.argsort(res[4], kind="mergesort")
                res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
            return (*res, np.ones((S, n), dtype=bool))

        qg_flat = qg_3d.reshape(n_rep * S, D)
        if not self.is_disk:
            self.last_pread_box_bytes = 0
            self.last_pread_cand_bytes = 0
            self.last_pread_span_bytes = 0
            self.last_pread_total_bytes = 0
            self.last_query_stats = {
                "certified": True,
                "blocks_total": 0,
                "blocks_visited": 0,
                "max_blocks": 0,
                "pread_box_bytes": 0,
                "pread_cand_bytes": 0,
                "pread_span_bytes": 0,
                "pread_total_bytes": 0,
            }
            q_mx = mx.array(qg_flat, dtype=mx.float32)
            top_vals: list[np.ndarray] = []
            top_idxs: list[np.ndarray] = []
            for s0 in range(0, n, chunk_toks):
                s1 = min(s0 + chunk_toks, n)
                k_blk = mx.array(self._k[s0:s1]).astype(mx.float32)
                ks_blk = mx.array(self._ks[s0:s1]).astype(mx.float32)
                lg = mx.matmul(q_mx, k_blk.T) * ks_blk[None, :]
                k_c = min(k_per_q, s1 - s0)
                if k_c >= s1 - s0:
                    idx_c = mx.broadcast_to(mx.arange(s1 - s0, dtype=mx.int32)[None, :], lg.shape)
                    val_c = lg
                else:
                    idx_c = mx.argpartition(-lg, k_c - 1, axis=1)[:, :k_c]
                    val_c = mx.take_along_axis(lg, idx_c, axis=1)
                mx.eval(idx_c, val_c)
                top_vals.append(np.array(val_c))
                top_idxs.append(np.array(idx_c, dtype=np.int32) + s0)

            if len(top_vals) == 1:
                per_row_i = top_idxs[0]  # (n_rep * S, k_c)
            else:
                all_v = np.concatenate(top_vals, axis=1)
                all_i = np.concatenate(top_idxs, axis=1)
                k_f = min(k_per_q, all_v.shape[1])
                part = np.argpartition(-all_v, k_f - 1, axis=1)[:, :k_f]
                per_row_i = np.take_along_axis(all_i, part, axis=1)

            per_s_i = per_row_i.reshape(n_rep, S, -1)
            sel_per_s: list[np.ndarray] = []
            for s in range(S):
                cand_s = per_s_i[:, s, :].reshape(-1).astype(np.int32)
                sel_per_s.append(self._expand_rows_ram(cand_s, expand_lo, expand_hi))
            non_empty_r = [ss for ss in sel_per_s if ss.size > 0]
            if not non_empty_r:
                return None
            sel_union = np.unique(np.concatenate(non_empty_r)).astype(np.int32)
            mask = np.zeros((S, int(sel_union.size)), dtype=bool)
            for s, ss in enumerate(sel_per_s):
                if ss.size > 0:
                    mask[s, np.searchsorted(sel_union, ss)] = True
            mask = np.maximum.accumulate(mask, axis=0)
            res_r = (
                self._k[sel_union],
                self._v[sel_union],
                self._ks[sel_union],
                self._vs[sel_union],
                self._pos[sel_union],
            )
            if not self._sorted and res_r[4].size > 1:
                ord_p = np.argsort(res_r[4], kind="mergesort")
                res_r = tuple(arr[ord_p] for arr in res_r)  # type: ignore[assignment]
                mask = mask[:, ord_p]
            return (*res_r, mask)

        # Disk mode: ONE shared box scan + ONE shared coalesced/QD=16 NVMe read,
        # then strictly isolated per-token Stage 2 scoring over each token's own Stage-1 blocks!
        self.last_pread_box_bytes = 0
        self.last_pread_cand_bytes = 0
        self.last_pread_span_bytes = 0
        self.last_pread_total_bytes = 0

        B = self.box_block_size
        top_b = max(self.box_top_blocks, 2 * k_per_q) if self.box_top_blocks > 0 else 0
        cand_blks, per_row_blks, box_bytes = self._select_candidate_blocks_per_row_disk(qg_flat, top_blocks_per_q=top_b)
        self.last_pread_box_bytes = box_bytes
        blks_data, cand_bytes = self._read_blocks_disk_counted(cand_blks)
        self.last_pread_cand_bytes = cand_bytes
        blk_cache: dict[int, np.ndarray] = {int(b): blks_data[i] for i, b in enumerate(cand_blks.tolist())}

        # Per-token Stage 2 scoring strictly restricted to token s's own candidate blocks (+ tail)
        per_s_blks_list: Optional[list[np.ndarray]] = None
        if per_row_blks is not None:
            pr3 = per_row_blks.reshape(n_rep, S, -1)
            per_s_blks_list = [np.unique(pr3[:, s, :]).astype(np.int32) for s in range(S)]

        sel_per_s = []
        exp_bytes_tot = 0
        for s in range(S):
            s_blks = cand_blks if per_s_blks_list is None else per_s_blks_list[s]
            k_parts, ks_parts, gidx_parts = [], [], []
            if s_blks.size > 0:
                b_pos = np.searchsorted(cand_blks, s_blks)
                sub_blks = blks_data[b_pos]
                k_parts.append(sub_blks["k"].reshape(-1, D))
                ks_parts.append(sub_blks["ks"].reshape(-1))
                gidx_parts.append((s_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1))
            if self._tail_n > 0:
                tn = self._tail_n
                k_parts.append(self._tail_k[:tn])
                ks_parts.append(self._tail_ks[:tn])
                gidx_parts.append(np.arange(self._n_blocks * B, n, dtype=np.int32))
            if not k_parts:
                sel_per_s.append(np.empty((0,), dtype=np.int32))
                continue
            k_c = k_parts[0] if len(k_parts) == 1 else np.concatenate(k_parts, axis=0)
            ks_c = ks_parts[0] if len(ks_parts) == 1 else np.concatenate(ks_parts, axis=0)
            gidx_c = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
            nc = int(k_c.shape[0])
            qs_mx = mx.array(qg_3d[:, s, :], dtype=mx.float32)  # (N_REP, D)
            tv_l, ti_l = [], []
            for c0 in range(0, nc, chunk_toks):
                c1 = min(c0 + chunk_toks, nc)
                kb = mx.array(k_c[c0:c1]).astype(mx.float32)
                ksb = mx.array(ks_c[c0:c1]).astype(mx.float32)
                lg = mx.matmul(qs_mx, kb.T) * ksb[None, :]
                kk = min(k_per_q, c1 - c0)
                if kk >= c1 - c0:
                    ic = mx.broadcast_to(mx.arange(c1 - c0, dtype=mx.int32)[None, :], lg.shape)
                    vc = lg
                else:
                    ic = mx.argpartition(-lg, kk - 1, axis=1)[:, :kk]
                    vc = mx.take_along_axis(lg, ic, axis=1)
                mx.eval(ic, vc)
                tv_l.append(np.array(vc))
                ti_l.append(gidx_c[np.array(ic, dtype=np.int32) + c0])
            if len(tv_l) == 1:
                cand_s = ti_l[0].reshape(-1)
            else:
                av = np.concatenate(tv_l, axis=1)
                ai = np.concatenate(ti_l, axis=1)
                kf = min(k_per_q, av.shape[1])
                part = np.argpartition(-av, kf - 1, axis=1)[:, :kf]
                cand_s = np.take_along_axis(ai, part, axis=1).reshape(-1)
            exp_s, eb = self._expand_rows_disk(cand_s.astype(np.int32), expand_lo, expand_hi, blk_cache)
            exp_bytes_tot += eb
            sel_per_s.append(exp_s)

        non_empty = [ss for ss in sel_per_s if ss.size > 0]
        if not non_empty:
            return None
        sel_union = np.unique(np.concatenate(non_empty)).astype(np.int32)
        res, gather_bytes = self._gather_indices_disk_counted(sel_union, cached_blks=blk_cache)
        span_bytes = exp_bytes_tot + gather_bytes
        mask = np.zeros((S, int(sel_union.size)), dtype=bool)
        for s, ss in enumerate(sel_per_s):
            if ss.size > 0:
                mask[s, np.searchsorted(sel_union, ss)] = True
        mask = np.maximum.accumulate(mask, axis=0)
        if not self._sorted and res[4].size > 1:
            ord_p = np.argsort(res[4], kind="mergesort")
            res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
            mask = mask[:, ord_p]

        self.last_pread_span_bytes = span_bytes
        self.last_pread_total_bytes = box_bytes + cand_bytes + span_bytes
        self.last_query_stats = {
            "certified": bool(self._n_blocks == 0 or cand_blks.size >= self._n_blocks),
            "blocks_total": int(self._n_blocks),
            "blocks_visited": int(cand_blks.size),
            "max_blocks": int(self._n_blocks),
            "pread_box_bytes": self.last_pread_box_bytes,
            "pread_cand_bytes": self.last_pread_cand_bytes,
            "pread_span_bytes": self.last_pread_span_bytes,
            "pread_total_bytes": self.last_pread_total_bytes,
        }
        return (*res, mask)

    @staticmethod
    def _stream_peak_subtracted_topk(
        q_mx: mx.array,      # (N_Q, D) float32
        k_arr: np.ndarray,   # (N_C, D) int8
        ks_arr: np.ndarray,  # (N_C,) float16
        top_tokens: int,
        chunk_toks: int,
    ) -> np.ndarray:
        """O(chunk_toks)-memory streaming 2-pass peak-subtracted exact top-K selector."""
        nc = int(k_arr.shape[0])
        ct = max(1, int(chunk_toks))
        if nc <= top_tokens:
            return np.arange(nc, dtype=np.int32)
        if nc <= ct:
            k_blk = mx.array(k_arr).astype(mx.float32)
            ks_blk = mx.array(ks_arr).astype(mx.float32)
            logits = mx.matmul(q_mx, k_blk.T) * ks_blk[None, :]
            logits_norm = logits - mx.max(logits, axis=1, keepdims=True)
            best_mx = mx.max(logits_norm, axis=0)
            sel_mx = mx.argpartition(-best_mx, top_tokens - 1)[:top_tokens]
            mx.eval(sel_mx)
            return np.array(sel_mx, dtype=np.int32)

        # Pass 1: find exact per-query maximum across all chunks in O(N_Q) memory
        nq = int(q_mx.shape[0])
        q_max = np.full((nq,), -np.inf, dtype=np.float32)
        for s0 in range(0, nc, ct):
            s1 = min(s0 + ct, nc)
            k_blk = mx.array(k_arr[s0:s1]).astype(mx.float32)
            ks_blk = mx.array(ks_arr[s0:s1]).astype(mx.float32)
            logits = mx.matmul(q_mx, k_blk.T) * ks_blk[None, :]
            c_max = mx.max(logits, axis=1)
            mx.eval(c_max)
            np.maximum(q_max, np.array(c_max, dtype=np.float32), out=q_max)

        # Pass 2: stream peak-subtracted max-over-queries and merge top-K in O(chunk_toks + top_tokens) memory
        q_max_mx = mx.array(q_max[:, None], dtype=mx.float32)
        best_v = np.empty((0,), dtype=np.float32)
        best_i = np.empty((0,), dtype=np.int32)
        for s0 in range(0, nc, ct):
            s1 = min(s0 + ct, nc)
            k_blk = mx.array(k_arr[s0:s1]).astype(mx.float32)
            ks_blk = mx.array(ks_arr[s0:s1]).astype(mx.float32)
            logits = mx.matmul(q_mx, k_blk.T) * ks_blk[None, :]
            b_c = mx.max(logits - q_max_mx, axis=0)
            k_c = min(top_tokens, s1 - s0)
            if k_c >= s1 - s0:
                idx_c = mx.arange(s1 - s0, dtype=mx.int32)
                val_c = b_c
            else:
                idx_c = mx.argpartition(-b_c, k_c - 1)[:k_c]
                val_c = mx.take(b_c, idx_c, axis=0)
            mx.eval(idx_c, val_c)
            cv = np.array(val_c, dtype=np.float32)
            ci = np.array(idx_c, dtype=np.int32) + s0
            if best_v.size == 0:
                best_v, best_i = cv, ci
            else:
                comb_v = np.concatenate([best_v, cv], axis=0)
                comb_i = np.concatenate([best_i, ci], axis=0)
                if comb_v.size > top_tokens:
                    part = np.argpartition(-comb_v, top_tokens - 1)[:top_tokens]
                    best_v = comb_v[part]
                    best_i = comb_i[part]
                else:
                    best_v, best_i = comb_v, comb_i
        return best_i

    def query_top_tokens(
        self,
        qg_rot: np.ndarray,  # (N_Q, D) float32
        top_tokens: int = 256,
        chunk_toks: int = 16384,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        """Retrieve top-K cold tokens via chunk-streamed per-query peak-subtracted int8 scoring."""
        n = self.n_tok
        if n == 0 or top_tokens <= 0:
            return None
        self.last_pread_box_bytes = 0
        self.last_pread_cand_bytes = 0
        self.last_pread_span_bytes = 0
        self.last_pread_total_bytes = 0

        if self.is_disk:
            if n <= top_tokens:
                res, cand_b = self._gather_indices_disk_counted(np.arange(n, dtype=np.int32))
                if not self._sorted and res[4].size > 1:
                    ord_p = np.argsort(res[4], kind="mergesort")
                    res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
                self.last_pread_cand_bytes = cand_b
                self.last_pread_total_bytes = cand_b
                self.last_query_stats = {
                    "certified": True,
                    "blocks_total": int(self._n_blocks),
                    "blocks_visited": int(self._n_blocks),
                    "max_blocks": int(self._n_blocks),
                    "pread_box_bytes": 0,
                    "pread_cand_bytes": cand_b,
                    "pread_span_bytes": 0,
                    "pread_total_bytes": cand_b,
                }
                return res
            B = self.box_block_size
            top_b = max(self.box_top_blocks, (top_tokens + B - 1) // B * 2) if self.box_top_blocks > 0 else 0
            cand_blks, _, box_bytes = self._select_candidate_blocks_per_row_disk(qg_rot, top_blocks_per_q=top_b)
            self.last_pread_box_bytes = box_bytes
            blks_data, cand_bytes = self._read_blocks_disk_counted(cand_blks)
            self.last_pread_cand_bytes = cand_bytes
            blk_cache: dict[int, np.ndarray] = {int(b): blks_data[i] for i, b in enumerate(cand_blks.tolist())}
            k_parts, ks_parts, gidx_parts = [], [], []
            if cand_blks.size > 0:
                k_parts.append(blks_data["k"].reshape(-1, self.d_h))
                ks_parts.append(blks_data["ks"].reshape(-1))
                gidx_parts.append((cand_blks[:, None] * B + np.arange(B, dtype=np.int32)[None, :]).reshape(-1))
            if self._tail_n > 0:
                tn = self._tail_n
                k_parts.append(self._tail_k[:tn])
                ks_parts.append(self._tail_ks[:tn])
                gidx_parts.append(np.arange(self._n_blocks * B, n, dtype=np.int32))
            k_cand = k_parts[0] if len(k_parts) == 1 else np.concatenate(k_parts, axis=0)
            ks_cand = ks_parts[0] if len(ks_parts) == 1 else np.concatenate(ks_parts, axis=0)
            gidx_cand = gidx_parts[0] if len(gidx_parts) == 1 else np.concatenate(gidx_parts, axis=0)
            nc = int(k_cand.shape[0])
            if nc <= top_tokens:
                sel = np.sort(gidx_cand).astype(np.int32)
            else:
                q_mx = mx.array(qg_rot, dtype=mx.float32)
                sel_local = self._stream_peak_subtracted_topk(q_mx, k_cand, ks_cand, top_tokens, chunk_toks)
                sel = np.sort(gidx_cand[sel_local]).astype(np.int32)
            res, span_b = self._gather_indices_disk_counted(sel, cached_blks=blk_cache)
            if not self._sorted and res[4].size > 1:
                ord_p = np.argsort(res[4], kind="mergesort")
                res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
            self.last_pread_span_bytes = span_b
            self.last_pread_total_bytes = box_bytes + cand_bytes + span_b
            self.last_query_stats = {
                "certified": bool(self._n_blocks == 0 or cand_blks.size >= self._n_blocks),
                "blocks_total": int(self._n_blocks),
                "blocks_visited": int(cand_blks.size),
                "max_blocks": int(self._n_blocks),
                "pread_box_bytes": self.last_pread_box_bytes,
                "pread_cand_bytes": self.last_pread_cand_bytes,
                "pread_span_bytes": self.last_pread_span_bytes,
                "pread_total_bytes": self.last_pread_total_bytes,
            }
            return res

        self.last_query_stats = {
            "certified": True,
            "blocks_total": 0,
            "blocks_visited": 0,
            "max_blocks": 0,
            "pread_box_bytes": 0,
            "pread_cand_bytes": 0,
            "pread_span_bytes": 0,
            "pread_total_bytes": 0,
        }
        if n <= top_tokens:
            res = (self._k[:n], self._v[:n], self._ks[:n], self._vs[:n], self._pos[:n])
            if not self._sorted and n > 1:
                ord_p = np.argsort(res[4], kind="mergesort")
                res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
            return res

        q_mx = mx.array(qg_rot, dtype=mx.float32)  # (N_Q, D) exact FP32 scoring
        sel = np.sort(self._stream_peak_subtracted_topk(q_mx, self._k[:n], self._ks[:n], top_tokens, chunk_toks)).astype(np.int32)
        res = (self._k[sel], self._v[sel], self._ks[sel], self._vs[sel], self._pos[sel])
        if not self._sorted and res[4].size > 1:
            ord_p = np.argsort(res[4], kind="mergesort")
            res = tuple(arr[ord_p] for arr in res)  # type: ignore[assignment]
        return res

    def query_top_pages(
        self,
        qg_rot: np.ndarray,
        top_pages: int = 8,
    ) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        return self.query_top_tokens(qg_rot, top_tokens=int(top_pages) * self.page_size)

    def all_positions(self) -> set[int]:
        if self.n_tok == 0:
            return set()
        if not self.is_disk:
            return set(self._pos[: self.n_tok].tolist())
        out: set[int] = set()
        if self._n_blocks > 0:
            bsz = self._disk_blk_bytes
            chunk_blks = max(1, (16 * 1024 * 1024) // max(1, bsz))
            for b0 in range(0, self._n_blocks, chunk_blks):
                b1 = min(b0 + chunk_blks, self._n_blocks)
                cnt = b1 - b0
                raw, _ = self._pread_blk_range_plain(b0, cnt)
                blks = np.frombuffer(raw, dtype=self._disk_blk_dtype, count=cnt)
                out.update(blks["pos"].reshape(-1).tolist())
        if self._tail_n > 0:
            out.update(self._tail_pos[: self._tail_n].tolist())
        return out

    def staging_host_bytes(self) -> int:
        """Exact byte count of the preallocated <B-token staging tail buffers in disk mode (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        return int(
            self._tail_k.nbytes
            + self._tail_v.nbytes
            + self._tail_ks.nbytes
            + self._tail_vs.nbytes
            + self._tail_pos.nbytes
        )

    def pos_index_host_bytes(self) -> int:
        """Exact host RAM bytes used by the unordered (pos, row) index (0 B on chronological streams)."""
        if self.is_disk and not self._sorted and self._uo_pos is not None:
            return int(self._uo_n * 8)
        return 0

    def host_bytes(self) -> int:
        """Exact honest byte count of live cold-archive data resident in host RAM.

        In NVMe Direct-I/O mode:
          - Chronological streams hold only the live partial tail (`_tail_n * (2*D + 8)` B;
            0 B on block boundaries, with fixed staging capacity reported separately by
            `staging_host_bytes()`).
          - Unordered L2 eviction streams additionally include the compact 8 B/tok `(pos, row)`
            index (`pos_index_host_bytes()`).
        In RAM mode: `n_tok * (2*D + 8)` B.
        """
        m_bytes = 0
        if self._m_mu_k is not None and self._m_mu_v is not None:
            m_bytes += int(self._m_mu_k.nbytes + self._m_mu_v.nbytes)
        if (not self._mbox_on_disk) and self._moment_boxes is not None and self._moment_n_blocks > 0:
            m_bytes += int(self._moment_n_blocks * self._moment_boxes.dtype.itemsize) + int(self._moment_n_blocks * 8)
        if self.is_disk:
            return int(self._tail_n * (2 * self.d_h + 8)) + self.pos_index_host_bytes() + m_bytes
        return int(self.n_tok * (2 * self.d_h + 8)) + m_bytes

    def disk_bytes(self) -> int:
        """Exact honest byte count stored on NVMe disk (0 in RAM mode)."""
        if not self.is_disk:
            return 0
        mbox_b = int(self._moment_n_blocks * self._disk_mbox_bytes) if self._mbox_on_disk else 0
        return int(self._n_blocks * (self._disk_blk_bytes + self._disk_box_bytes)) + mbox_b

    def n_tokens(self) -> int:
        return int(self.n_tok)


def select_l4_groups(
    k_ep_per_layer: list[list[int]],
    l4_cfg: L4Config,
) -> list[list[bool]]:
    """Select which (layer, kv_group) pairs receive L4 cold-archive paging."""
    n_layers = len(k_ep_per_layer)
    n_kv = len(k_ep_per_layer[0])
    if not l4_cfg.enabled:
        return [[False] * n_kv for _ in range(n_layers)]
    if l4_cfg.min_k_ep_for_l4 > 0:
        return [[k >= l4_cfg.min_k_ep_for_l4 for k in row] for row in k_ep_per_layer]
    flat = sorted(
        ((k_ep_per_layer[l][g], l, g) for l in range(n_layers) for g in range(n_kv)),
        reverse=True,
    )
    n_keep = max(1, int(round(len(flat) * l4_cfg.top_group_frac)))
    mask = [[False] * n_kv for _ in range(n_layers)]
    for _, l, g in flat[:n_keep]:
        mask[l][g] = True
    return mask
