"""Linux O_DIRECT page-aligned NVMe I/O and async prefetcher for HorizonKV.

Standalone experimental I/O primitive providing zero-page-cache direct I/O on
Linux filesystems that support ``O_DIRECT`` (ext4, xfs, btrfs, raw NVMe) using
4 KiB page-aligned ``mmap`` bounce buffers, with automatic graceful fallback to
buffered I/O + ``POSIX_FADV_DONTNEED`` when ``O_DIRECT`` is unsupported.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import errno
try:
    import fcntl
except ImportError:
    fcntl = None  # type: ignore[assignment]
import mmap
import os
import sys
import threading
import uuid
from pathlib import Path
from typing import Iterator, Optional, Sequence, Union

__all__ = [
    "SECTOR_SIZE",
    "DirectIOFile",
    "AsyncDirectPrefetcher",
    "DirectIOScheduler",
    "coalesce_spans",
    "supports_o_direct",
]

SECTOR_SIZE = 4096
_IS_LINUX = sys.platform.startswith("linux")
_IS_DARWIN = sys.platform == "darwin"
_IS_WINDOWS = sys.platform == "win32"
_O_DIRECT = getattr(os, "O_DIRECT", 0)
# Windows: os.open defaults to text mode; binary records must carry O_BINARY.
_O_BIN = getattr(os, "O_BINARY", 0)
_F_NOCACHE = getattr(fcntl, "F_NOCACHE", 48) if fcntl is not None else 48
_HAS_FADVISE = hasattr(os, "posix_fadvise") and hasattr(os, "POSIX_FADV_DONTNEED")
_UNSUPPORTED_ODIRECT_ERRNOS = frozenset({errno.EINVAL, errno.EOPNOTSUPP, errno.EPERM})


def _align_down(value: int, align: int = SECTOR_SIZE) -> int:
    return value & ~(align - 1)


def _align_up(value: int, align: int = SECTOR_SIZE) -> int:
    return (value + align - 1) & ~(align - 1)


_TLS_ODIRECT = threading.local()
_TLS_ODIRECT_MAX_BYTES = 8 * 1024 * 1024  # Retain up to 8 MiB per thread


def _alloc_aligned(size: int) -> mmap.mmap:
    """Allocate a 4 KiB page-aligned anonymous buffer suitable for O_DIRECT."""
    aligned = max(SECTOR_SIZE, _align_up(size))
    return mmap.mmap(-1, aligned, flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS)


@contextlib.contextmanager
def _borrow_aligned(size: int, *, pooled: bool = True) -> Iterator[mmap.mmap]:
    """Borrow a 4 KiB-aligned anonymous mmap buffer from a per-thread pool.

    Reusing a thread-local buffer eliminates per-call ``mmap``/``munmap``
    syscalls, ``mmap_lock`` contention, page faults, and TLB shootdowns under
    concurrent Linux ``O_DIRECT`` reads and writes. Oversized or re-entrant
    borrows safely fall back to a one-shot allocation.
    """
    aligned = max(SECTOR_SIZE, _align_up(size))
    if (not pooled) or aligned > _TLS_ODIRECT_MAX_BYTES or getattr(_TLS_ODIRECT, "in_use", False):
        buf = _alloc_aligned(aligned)
        try:
            yield buf
        finally:
            buf.close()
        return

    buf: Optional[mmap.mmap] = getattr(_TLS_ODIRECT, "buf", None)
    cap: int = getattr(_TLS_ODIRECT, "cap", 0)
    if buf is None or getattr(buf, "closed", False) or cap < aligned:
        if buf is not None and not getattr(buf, "closed", False):
            try:
                buf.close()
            except Exception:
                pass
        # Grow geometrically (min 256 KiB) to amortize allocations across block sizes.
        new_cap = max(aligned, 256 * 1024)
        if new_cap <= _TLS_ODIRECT_MAX_BYTES:
            p2 = SECTOR_SIZE
            while p2 < new_cap and p2 < _TLS_ODIRECT_MAX_BYTES:
                p2 <<= 1
            new_cap = min(max(new_cap, p2), _TLS_ODIRECT_MAX_BYTES)
        buf = _alloc_aligned(new_cap)
        _TLS_ODIRECT.buf = buf
        _TLS_ODIRECT.cap = new_cap

    _TLS_ODIRECT.in_use = True
    try:
        yield buf
    finally:
        _TLS_ODIRECT.in_use = False


def supports_o_direct(directory: Union[str, Path]) -> bool:
    """Return True if ``directory`` is on a Linux filesystem that accepts O_DIRECT."""
    if not (_IS_LINUX and _O_DIRECT):
        return False
    probe = Path(directory) / f".hkv_odirect_probe_{os.getpid()}_{uuid.uuid4().hex}"
    fd = -1
    created = False
    try:
        fd = os.open(
            str(probe),
            os.O_RDWR | os.O_CREAT | os.O_EXCL | _O_DIRECT,
            0o600,
        )
        created = True
        buf = _alloc_aligned(SECTOR_SIZE)
        try:
            with memoryview(buf) as full_mv:
                os.pwritev(fd, [full_mv[:SECTOR_SIZE]], 0)
        finally:
            buf.close()
        return True
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if created:
            try:
                probe.unlink(missing_ok=True)
            except OSError:
                pass


class DirectIOFile:
    """Page-aligned Linux ``O_DIRECT`` file wrapper with transparent fallback.

    Supports arbitrary ``(offset, length)`` ``pread`` and ``pwrite`` calls while
    preserving exact logical file length and EOF semantics across both direct
    and buffered paths:
    - On ``O_DIRECT`` descriptors, I/O uses ``os.preadv`` / ``os.pwritev`` into
      4 KiB-aligned anonymous ``mmap`` buffers. Unaligned writes perform
      sector-aligned read-modify-write under a per-instance lock, and
      ``fdatasync()`` / ``close()`` truncate the physical file back to
      ``logical_size`` so no trailing sector zero-padding leaks on disk.
    - When ``O_DIRECT`` is rejected (at ``open()`` or on first I/O), falls back
      to buffered ``os.pread`` / ``os.pwrite`` with ``F_NOCACHE`` (macOS) or
      ``POSIX_FADV_DONTNEED`` (Linux).
    - Note: concurrent writes to the same file across *separate* ``DirectIOFile``
      handles require external coordination.
    """

    def __init__(
        self,
        path: Union[str, Path],
        *,
        read_only: bool = False,
        truncate: bool = False,
        use_o_direct: bool = True,
        use_buffer_pool: bool = True,
        mode: int = 0o600,
    ) -> None:
        self.path = Path(path)
        self.read_only = bool(read_only)
        self._mode = int(mode)
        self._fd: int = -1
        self._o_direct: bool = False
        self._use_buffer_pool: bool = bool(use_buffer_pool)
        self._logical_size: int = 0
        self._write_lock = threading.Lock()

        flags = os.O_RDONLY if read_only else (os.O_RDWR | os.O_CREAT)
        if truncate and not read_only:
            flags |= os.O_TRUNC
        # Windows: binary records must not go through text-mode translation.
        flags |= _O_BIN

        if use_o_direct and _IS_LINUX and _O_DIRECT:
            try:
                self._fd = os.open(str(self.path), flags | _O_DIRECT, self._mode)
                self._o_direct = True
            except OSError as exc:
                if exc.errno not in _UNSUPPORTED_ODIRECT_ERRNOS:
                    raise
                self._fd = os.open(str(self.path), flags, self._mode)
                self._o_direct = False
        else:
            self._fd = os.open(str(self.path), flags, self._mode)
            self._o_direct = False

        if not self._o_direct and _IS_DARWIN and fcntl is not None:
            try:
                fcntl.fcntl(self._fd, _F_NOCACHE, 1)
            except OSError:
                pass

        self._logical_size = int(os.fstat(self._fd).st_size)

    def _fallback_to_buffered(self) -> None:
        """Clear O_DIRECT in-place on the existing fd if runtime I/O rejects O_DIRECT."""
        if not self._o_direct:
            return
        # Truncate any pending 4 KiB sector padding before leaving O_DIRECT mode.
        self._sync_logical_size()
        if self._fd >= 0 and _O_DIRECT and fcntl is not None:
            cur_flags = fcntl.fcntl(self._fd, fcntl.F_GETFL)
            fcntl.fcntl(self._fd, fcntl.F_SETFL, cur_flags & ~_O_DIRECT)
        self._o_direct = False

    @property
    def fd(self) -> int:
        return self._fd

    @property
    def is_o_direct(self) -> bool:
        return self._o_direct

    @property
    def logical_size(self) -> int:
        return self._logical_size

    def _fadvise(self, offset: int, length: int) -> None:
        if not self._o_direct and _HAS_FADVISE and self._fd >= 0:
            try:
                os.posix_fadvise(self._fd, offset, length, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def _preadv_aligned_slice(self, aligned_off: int, aligned_len: int, lead: int, size: int) -> bytes:
        with _borrow_aligned(aligned_len, pooled=self._use_buffer_pool) as buf:
            got = 0
            with memoryview(buf) as full_mv:
                while got < aligned_len:
                    rem = aligned_len - got
                    with full_mv[got:aligned_len] as slice_mv:
                        n = os.preadv(self._fd, [slice_mv], aligned_off + got)
                    if n <= 0:
                        break
                    got += n
                    if n < rem:
                        if got >= lead + size:
                            break
                        if (got % SECTOR_SIZE) != 0:
                            raise OSError(
                                errno.EINVAL,
                                f"Misaligned short O_DIRECT read ({got} < {lead + size})",
                            )
                if got < lead + size:
                    raise EOFError(
                        f"Unexpected EOF in O_DIRECT pread of {size} bytes at offset {aligned_off + lead} "
                        f"(got {max(0, got - lead)})"
                    )
                return bytes(full_mv[lead : lead + size])

    def _preadv_aligned_raw(
        self, aligned_off: int, aligned_len: int, expected_existing: int
    ) -> bytearray:
        with _borrow_aligned(aligned_len, pooled=self._use_buffer_pool) as buf:
            got = 0
            with memoryview(buf) as full_mv:
                while got < aligned_len:
                    rem = aligned_len - got
                    with full_mv[got:aligned_len] as slice_mv:
                        n = os.preadv(self._fd, [slice_mv], aligned_off + got)
                    if n <= 0:
                        break
                    got += n
                    if n < rem:
                        if got >= expected_existing:
                            break
                        if (got % SECTOR_SIZE) != 0:
                            raise OSError(
                                errno.EINVAL,
                                f"Misaligned short O_DIRECT read ({got} < expected {expected_existing})",
                            )
                if got < expected_existing:
                    raise OSError(
                        errno.EIO,
                        f"Short O_DIRECT RMW read: got {got} bytes < expected {expected_existing}",
                    )
                return bytearray(full_mv[:got])

    def _pwritev_aligned(self, aligned_off: int, payload: memoryview) -> None:
        total = len(payload)
        assert aligned_off % SECTOR_SIZE == 0 and total % SECTOR_SIZE == 0
        with _borrow_aligned(total, pooled=self._use_buffer_pool) as buf:
            buf[:total] = payload
            written = 0
            with memoryview(buf) as full_mv:
                while written < total:
                    with full_mv[written:total] as slice_mv:
                        n = os.pwritev(self._fd, [slice_mv], aligned_off + written)
                    if n <= 0:
                        raise OSError(f"Short O_DIRECT pwritev at offset {aligned_off + written}")
                    written += n

    def _pread_buffered(self, size: int, offset: int, drop_cache: bool) -> bytes:
        if _IS_WINDOWS:
            # No os.pread on Windows, and os.dup shares the file offset with the
            # original fd (a concurrent lseek would race). Reopen an independent
            # handle per call; O_BINARY keeps raw bytes intact.
            r_fd = os.open(str(self.path), os.O_RDONLY | _O_BIN)
            try:
                os.lseek(r_fd, offset, os.SEEK_SET)
                chunks: list[bytes] = []
                got = 0
                while got < size:
                    chunk = os.read(r_fd, size - got)
                    if not chunk:
                        raise EOFError(
                            f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})"
                        )
                    chunks.append(chunk)
                    got += len(chunk)
            finally:
                os.close(r_fd)
            return chunks[0] if len(chunks) == 1 else b"".join(chunks)
        chunks: list[bytes] = []
        got = 0
        while got < size:
            chunk = os.pread(self._fd, size - got, offset + got)
            if not chunk:
                raise EOFError(f"Unexpected EOF reading {size} bytes at offset {offset} (got {got})")
            chunks.append(chunk)
            got += len(chunk)
        if drop_cache:
            self._fadvise(offset, size)
        return chunks[0] if len(chunks) == 1 else b"".join(chunks)

    def pread(self, size: int, offset: int, *, drop_cache: bool = True) -> bytes:
        """Read exactly ``size`` bytes starting at ``offset``."""
        if size < 0 or offset < 0:
            raise ValueError(f"Invalid pread arguments: size={size}, offset={offset}")
        if size == 0:
            return b""
        if self._fd < 0:
            raise ValueError("DirectIOFile is closed")
        if offset + size > self._logical_size:
            raise EOFError(
                f"Read past logical EOF: offset={offset}, size={size}, logical_size={self._logical_size}"
            )

        if not self._o_direct:
            return self._pread_buffered(size, offset, drop_cache)

        aligned_off = _align_down(offset)
        lead = offset - aligned_off
        aligned_len = _align_up(lead + size)
        try:
            return self._preadv_aligned_slice(aligned_off, aligned_len, lead, size)
        except OSError as exc:
            if exc.errno not in _UNSUPPORTED_ODIRECT_ERRNOS:
                raise
            with self._write_lock:
                self._fallback_to_buffered()
            return self._pread_buffered(size, offset, drop_cache)

    def _pwrite_buffered(self, mv: memoryview, offset: int, drop_cache: bool) -> int:
        total = len(mv)
        if _IS_WINDOWS:
            # Reuse self._fd under _write_lock: avoids 2.8ms reopen cost per call.
            # O_BINARY is already set on self._fd by __init__.
            if self._fd >= 0:
                w_fd = self._fd
            else:
                w_fd = os.open(str(self.path), os.O_RDWR | _O_BIN)
            try:
                os.lseek(w_fd, offset, os.SEEK_SET)
                written = 0
                while written < total:
                    n = os.write(w_fd, mv[written:])
                    if n <= 0:
                        raise OSError(f"Short pwrite at offset {offset + written}")
                    written += n
            finally:
                if w_fd != self._fd:
                    os.close(w_fd)
            self._logical_size = max(self._logical_size, offset + total)
            return total
        written = 0
        while written < total:
            n = os.pwrite(self._fd, mv[written:], offset + written)
            if n <= 0:
                raise OSError(f"Short pwrite at offset {offset + written}")
            written += n
        self._logical_size = max(self._logical_size, offset + total)
        if drop_cache:
            self._fadvise(offset, total)
        return total

    def pwrite(self, data: Union[bytes, bytearray, memoryview], offset: int, *, drop_cache: bool = True) -> int:
        """Write ``data`` at ``offset``, preserving surrounding bytes on unaligned O_DIRECT writes."""
        if self.read_only:
            raise PermissionError("DirectIOFile opened read-only")
        if offset < 0:
            raise ValueError(f"Invalid pwrite offset: {offset}")
        if self._fd < 0:
            raise ValueError("DirectIOFile is closed")

        mv = memoryview(data)
        if not mv.c_contiguous:
            mv = memoryview(mv.tobytes())
        if mv.format != "B" or mv.ndim != 1:
            mv = mv.cast("B")
        total = len(mv)
        if total == 0:
            return 0

        with self._write_lock:
            if self._fd < 0:
                raise ValueError("DirectIOFile is closed")
            if not self._o_direct:
                return self._pwrite_buffered(mv, offset, drop_cache)

            aligned_off = _align_down(offset)
            lead = offset - aligned_off
            aligned_len = _align_up(lead + total)

            try:
                if lead == 0 and total == aligned_len:
                    self._pwritev_aligned(aligned_off, mv)
                else:
                    expected_existing = max(0, min(aligned_len, self._logical_size - aligned_off))
                    existing = self._preadv_aligned_raw(aligned_off, aligned_len, expected_existing)
                    if len(existing) < aligned_len:
                        existing.extend(b"\x00" * (aligned_len - len(existing)))
                    existing[lead : lead + total] = mv
                    self._pwritev_aligned(aligned_off, memoryview(existing))
                self._logical_size = max(self._logical_size, offset + total)
                return total
            except OSError as exc:
                if exc.errno not in _UNSUPPORTED_ODIRECT_ERRNOS:
                    raise
                self._fallback_to_buffered()
                return self._pwrite_buffered(mv, offset, drop_cache)

    def _sync_logical_size(self) -> None:
        if self._o_direct and not self.read_only and self._fd >= 0:
            st_size = int(os.fstat(self._fd).st_size)
            if st_size > self._logical_size:
                os.ftruncate(self._fd, self._logical_size)

    def fdatasync(self) -> None:
        with self._write_lock:
            if self._fd < 0:
                return
            self._sync_logical_size()
            if hasattr(os, "fdatasync"):
                os.fdatasync(self._fd)
            else:
                os.fsync(self._fd)

    def close(self) -> None:
        with self._write_lock:
            if self._fd < 0:
                return
            try:
                self._sync_logical_size()
            finally:
                try:
                    os.close(self._fd)
                finally:
                    self._fd = -1

    def __enter__(self) -> "DirectIOFile":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def coalesce_spans(
    spans: Sequence[tuple[int, int]],
    *,
    max_coalesce_bytes: int = 2 * 1024 * 1024,
    max_gap_bytes: int = 0,
    align_sectors: bool = False,
) -> list[tuple[int, int, list[tuple[int, int, int]]]]:
    """Merge adjacent, overlapping, or nearby ``(offset, size)`` read spans.

    Returns a list of ``(run_offset, run_size, slices)`` tuples where each
    element of ``slices`` is ``(orig_index, rel_offset, length)`` mapping bytes
    out of the coalesced read back into the caller's original span order.
    Zero-length spans are omitted from I/O runs and return ``b""`` directly.
    """
    if max_coalesce_bytes <= 0:
        raise ValueError(f"max_coalesce_bytes must be positive, got {max_coalesce_bytes}")
    if max_gap_bytes < 0:
        raise ValueError(f"max_gap_bytes must be non-negative, got {max_gap_bytes}")

    non_empty: list[tuple[int, int, int]] = []
    for idx, (off_raw, sz_raw) in enumerate(spans):
        off = int(off_raw)
        sz = int(sz_raw)
        if off < 0 or sz < 0:
            raise ValueError(f"Invalid span at index {idx}: offset={off}, size={sz}")
        if sz > 0:
            non_empty.append((off, sz, idx))

    if not non_empty:
        return []

    non_empty.sort(key=lambda item: (item[0], -item[1], item[2]))
    runs: list[tuple[int, int, list[tuple[int, int, int]]]] = []
    run_start, first_sz, first_idx = non_empty[0]
    run_end = run_start + first_sz
    run_items: list[tuple[int, int, int]] = [(first_idx, run_start, first_sz)]

    for off, sz, idx in non_empty[1:]:
        end = off + sz
        cand_end = max(run_end, end)
        if align_sectors:
            contiguous = _align_down(off) <= _align_up(run_end) + max_gap_bytes
        else:
            contiguous = off <= run_end + max_gap_bytes
        if contiguous and (cand_end - run_start) <= max_coalesce_bytes:
            run_end = cand_end
            run_items.append((idx, off, sz))
        else:
            runs.append(
                (
                    run_start,
                    run_end - run_start,
                    [(i, o - run_start, s) for i, o, s in run_items],
                )
            )
            run_start = off
            run_end = end
            run_items = [(idx, off, sz)]

    runs.append(
        (
            run_start,
            run_end - run_start,
            [(i, o - run_start, s) for i, o, s in run_items],
        )
    )
    return runs


def _combine_run_futures(
    total_items: int,
    run_futs: list[tuple[concurrent.futures.Future[bytes], list[tuple[int, int, int]]]],
) -> concurrent.futures.Future[list[bytes]]:
    """Combine per-run read futures without occupying a worker thread (deadlock-free)."""
    out_fut: concurrent.futures.Future[list[bytes]] = concurrent.futures.Future()
    if not run_futs:
        out_fut.set_result([b""] * total_items)
        return out_fut

    results: list[bytes] = [b""] * total_items
    lock = threading.Lock()
    remaining = len(run_futs)
    first_exc: Optional[BaseException] = None

    def _on_done(
        fut: concurrent.futures.Future[bytes],
        slices: list[tuple[int, int, int]],
    ) -> None:
        nonlocal remaining, first_exc
        if fut.cancelled():
            exc: Optional[BaseException] = concurrent.futures.CancelledError()
            data: Optional[bytes] = None
        else:
            exc = fut.exception()
            data = None if exc is not None else fut.result()

        done_now = False
        with lock:
            if exc is not None:
                if first_exc is None:
                    first_exc = exc
            elif first_exc is None and data is not None:
                mv = memoryview(data)
                data_len = len(data)
                for orig_idx, rel_off, length in slices:
                    if rel_off == 0 and length == data_len:
                        results[orig_idx] = data
                    else:
                        results[orig_idx] = bytes(mv[rel_off : rel_off + length])
            remaining -= 1
            done_now = remaining == 0

        if done_now and not out_fut.done():
            if first_exc is not None:
                out_fut.set_exception(first_exc)
            else:
                out_fut.set_result(results)

    for fut, slices in run_futs:
        fut.add_done_callback(lambda f, s=slices: _on_done(f, s))
    return out_fut


class AsyncDirectPrefetcher:
    """Overlaps parallel background NVMe ``DirectIOFile`` reads with GPU compute.

    Adjacent/overlapping spans are optionally coalesced before submission, and
    batch results are gathered via non-blocking completion callbacks so
    concurrent callers can never deadlock the worker pool.
    """

    def __init__(self, max_workers: int = 4) -> None:
        self._pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(max_workers)),
            thread_name_prefix="hkv-odirect",
        )

    def submit_batch(
        self,
        dio: DirectIOFile,
        spans: Sequence[tuple[int, int]],
        *,
        drop_cache: bool = True,
        coalesce: bool = True,
        max_coalesce_bytes: int = 2 * 1024 * 1024,
        max_gap_bytes: int = 0,
    ) -> concurrent.futures.Future[list[bytes]]:
        """Submit ``(offset, size)`` reads across the worker pool and return a combined Future."""
        span_list = [(int(off), int(sz)) for off, sz in spans]
        for idx, (off, sz) in enumerate(span_list):
            if off < 0 or sz < 0:
                raise ValueError(f"Invalid span at index {idx}: offset={off}, size={sz}")

        if not span_list:
            fut: concurrent.futures.Future[list[bytes]] = concurrent.futures.Future()
            fut.set_result([])
            return fut

        if coalesce:
            runs = coalesce_spans(
                span_list,
                max_coalesce_bytes=max_coalesce_bytes,
                max_gap_bytes=max_gap_bytes,
                align_sectors=dio.is_o_direct,
            )
        else:
            runs = [
                (off, sz, [(idx, 0, sz)])
                for idx, (off, sz) in enumerate(span_list)
                if sz > 0
            ]

        if not runs:
            fut = concurrent.futures.Future()
            fut.set_result([b""] * len(span_list))
            return fut

        run_futs = [
            (self._pool.submit(dio.pread, run_sz, run_off, drop_cache=drop_cache), slices)
            for run_off, run_sz, slices in runs
        ]
        return _combine_run_futures(len(span_list), run_futs)

    def close(self) -> None:
        self._pool.shutdown(wait=True)

    def __enter__(self) -> "AsyncDirectPrefetcher":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


class _InflightWrite:
    __slots__ = ("dio", "start", "end", "future")

    def __init__(
        self,
        dio: DirectIOFile,
        start: int,
        end: int,
        future: concurrent.futures.Future[int],
    ) -> None:
        self.dio = dio
        self.start = start
        self.end = end
        self.future = future


class DirectIOScheduler:
    """Separated read/write NVMe scheduler for ``DirectIOFile``.

    Keeps foreground reads on a dedicated concurrent read pool (default 4
    workers) and background writes / ``fdatasync`` calls on a separate write
    lane (default 1 FIFO worker) so cold restores never stall behind queued
    spill writes or flushes:
    - Reads targeting non-overlapping byte ranges (or different files) execute
      immediately on the read pool with zero wait on queued background writes.
    - Reads overlapping an in-flight write on the *same* ``DirectIOFile`` wait
      only for those overlapping write future(s) to finish before issuing
      ``pread``, preserving strict read-your-own-writes consistency.
    - Multi-span reads support adjacent/overlapping span coalescing via
      :func:`coalesce_spans` and deadlock-free callback gathering.
    """

    def __init__(self, *, read_workers: int = 4, write_workers: int = 1) -> None:
        self._read_workers = max(1, int(read_workers))
        self._write_workers = max(1, int(write_workers))
        self._read_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._read_workers,
            thread_name_prefix="hkv-dio-rd",
        )
        self._write_pool = concurrent.futures.ThreadPoolExecutor(
            max_workers=self._write_workers,
            thread_name_prefix="hkv-dio-wr",
        )
        self._lock = threading.Lock()
        self._inflight_writes: dict[int, list[_InflightWrite]] = {}
        self._inflight_syncs: dict[int, list[concurrent.futures.Future[None]]] = {}
        self._closed = False
        self._reads_submitted = 0
        self._read_runs_issued = 0
        self._writes_submitted = 0
        self._syncs_submitted = 0
        self._bytes_read = 0
        self._bytes_written = 0
        self._read_write_waits = 0

    def _effective_range(self, dio: DirectIOFile, offset: int, size: int) -> tuple[int, int]:
        end = offset + size
        if dio.is_o_direct:
            return _align_down(offset), _align_up(end)
        return offset, end

    def _overlapping_write_futures_locked(
        self,
        dio: DirectIOFile,
        start: int,
        end: int,
    ) -> list[concurrent.futures.Future[int]]:
        entries = self._inflight_writes.get(id(dio))
        if not entries:
            return []
        return [e.future for e in entries if e.start < end and start < e.end]

    def _retire_write(self, dio_id: int, entry: _InflightWrite) -> None:
        with self._lock:
            entries = self._inflight_writes.get(dio_id)
            if entries is not None:
                try:
                    entries.remove(entry)
                except ValueError:
                    pass
                if not entries:
                    self._inflight_writes.pop(dio_id, None)

    def _retire_sync(self, dio_id: int, fut: concurrent.futures.Future[None]) -> None:
        with self._lock:
            entries = self._inflight_syncs.get(dio_id)
            if entries is not None:
                try:
                    entries.remove(fut)
                except ValueError:
                    pass
                if not entries:
                    self._inflight_syncs.pop(dio_id, None)

    def submit_write(
        self,
        dio: DirectIOFile,
        data: Union[bytes, bytearray, memoryview],
        offset: int,
        *,
        drop_cache: bool = True,
        copy_mutable: bool = True,
    ) -> concurrent.futures.Future[int]:
        """Queue a background write on the dedicated write lane."""
        off = int(offset)
        if off < 0:
            raise ValueError(f"Invalid write offset: {off}")
        payload: Union[bytes, bytearray, memoryview] = (
            data if (isinstance(data, bytes) or not copy_mutable) else bytes(memoryview(data))
        )
        size = len(payload)
        if size == 0:
            fut: concurrent.futures.Future[int] = concurrent.futures.Future()
            fut.set_result(0)
            return fut

        dio_id = id(dio)
        eff_start, eff_end = self._effective_range(dio, off, size)
        out_fut: concurrent.futures.Future[int] = concurrent.futures.Future()
        entry = _InflightWrite(dio, eff_start, eff_end, out_fut)

        with self._lock:
            if self._closed:
                raise RuntimeError("DirectIOScheduler is closed")
            deps = (
                self._overlapping_write_futures_locked(dio, eff_start, eff_end)
                if self._write_workers > 1
                else []
            )
            self._inflight_writes.setdefault(dio_id, []).append(entry)
            self._writes_submitted += 1
            self._bytes_written += size

        def _run_write() -> None:
            try:
                if deps:
                    concurrent.futures.wait(deps)
                nw = dio.pwrite(payload, off, drop_cache=drop_cache)
                if not out_fut.done():
                    out_fut.set_result(nw)
            except BaseException as exc:
                if not out_fut.done():
                    out_fut.set_exception(exc)
            finally:
                self._retire_write(dio_id, entry)

        try:
            self._write_pool.submit(_run_write)
        except BaseException:
            self._retire_write(dio_id, entry)
            raise
        return out_fut

    def submit_fdatasync(self, dio: DirectIOFile) -> concurrent.futures.Future[None]:
        """Queue an ``fdatasync`` on the write lane ordered after all prior writes to ``dio``."""
        dio_id = id(dio)
        out_fut: concurrent.futures.Future[None] = concurrent.futures.Future()

        with self._lock:
            if self._closed:
                raise RuntimeError("DirectIOScheduler is closed")
            deps = (
                [e.future for e in self._inflight_writes.get(dio_id, ())]
                if self._write_workers > 1
                else []
            )
            self._inflight_syncs.setdefault(dio_id, []).append(out_fut)
            self._syncs_submitted += 1

        def _run_sync() -> None:
            try:
                if deps:
                    concurrent.futures.wait(deps)
                dio.fdatasync()
                if not out_fut.done():
                    out_fut.set_result(None)
            except BaseException as exc:
                if not out_fut.done():
                    out_fut.set_exception(exc)
            finally:
                self._retire_sync(dio_id, out_fut)

        try:
            self._write_pool.submit(_run_sync)
        except BaseException:
            self._retire_sync(dio_id, out_fut)
            raise
        return out_fut

    def _submit_read_run(
        self,
        dio: DirectIOFile,
        size: int,
        offset: int,
        *,
        drop_cache: bool,
    ) -> concurrent.futures.Future[bytes]:
        eff_start, eff_end = self._effective_range(dio, offset, size)
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectIOScheduler is closed")
            deps = self._overlapping_write_futures_locked(dio, eff_start, eff_end)
            self._read_runs_issued += 1
            self._bytes_read += size
            if deps:
                self._read_write_waits += 1

        def _run_read() -> bytes:
            if deps:
                concurrent.futures.wait(deps)
            return dio.pread(size, offset, drop_cache=drop_cache)

        return self._read_pool.submit(_run_read)

    def submit_read(
        self,
        dio: DirectIOFile,
        size: int,
        offset: int,
        *,
        drop_cache: bool = True,
    ) -> concurrent.futures.Future[bytes]:
        """Submit a single foreground read on the dedicated read pool."""
        sz = int(size)
        off = int(offset)
        if sz < 0 or off < 0:
            raise ValueError(f"Invalid read arguments: size={sz}, offset={off}")
        with self._lock:
            if self._closed:
                raise RuntimeError("DirectIOScheduler is closed")
            self._reads_submitted += 1
        if sz == 0:
            fut: concurrent.futures.Future[bytes] = concurrent.futures.Future()
            fut.set_result(b"")
            return fut
        return self._submit_read_run(dio, sz, off, drop_cache=drop_cache)

    def submit_read_batch(
        self,
        dio: DirectIOFile,
        spans: Sequence[tuple[int, int]],
        *,
        drop_cache: bool = True,
        coalesce: bool = True,
        max_coalesce_bytes: int = 2 * 1024 * 1024,
        max_gap_bytes: int = 0,
    ) -> concurrent.futures.Future[list[bytes]]:
        """Submit a batch of foreground ``(offset, size)`` reads on the dedicated read pool."""
        span_list = [(int(off), int(sz)) for off, sz in spans]
        for idx, (off, sz) in enumerate(span_list):
            if off < 0 or sz < 0:
                raise ValueError(f"Invalid span at index {idx}: offset={off}, size={sz}")

        with self._lock:
            if self._closed:
                raise RuntimeError("DirectIOScheduler is closed")
            self._reads_submitted += len(span_list)

        if not span_list:
            fut: concurrent.futures.Future[list[bytes]] = concurrent.futures.Future()
            fut.set_result([])
            return fut

        if coalesce:
            runs = coalesce_spans(
                span_list,
                max_coalesce_bytes=max_coalesce_bytes,
                max_gap_bytes=max_gap_bytes,
                align_sectors=dio.is_o_direct,
            )
        else:
            runs = [
                (off, sz, [(idx, 0, sz)])
                for idx, (off, sz) in enumerate(span_list)
                if sz > 0
            ]

        if not runs:
            fut = concurrent.futures.Future()
            fut.set_result([b""] * len(span_list))
            return fut

        run_futs = [
            (self._submit_read_run(dio, run_sz, run_off, drop_cache=drop_cache), slices)
            for run_off, run_sz, slices in runs
        ]
        return _combine_run_futures(len(span_list), run_futs)

    def flush_writes(self, dio: Optional[DirectIOFile] = None) -> None:
        """Wait for all currently queued background writes/syncs (optionally for one file)."""
        with self._lock:
            if dio is not None:
                dio_id = id(dio)
                futs: list[concurrent.futures.Future] = [
                    e.future for e in self._inflight_writes.get(dio_id, ())
                ]
                futs.extend(self._inflight_syncs.get(dio_id, ()))
            else:
                futs = [
                    e.future
                    for entries in self._inflight_writes.values()
                    for e in entries
                ]
                for syncs in self._inflight_syncs.values():
                    futs.extend(syncs)
        if not futs:
            return
        concurrent.futures.wait(futs)
        for fut in futs:
            fut.result()

    def stats(self) -> dict[str, int]:
        """Return scheduler I/O counters."""
        with self._lock:
            inflight_w = sum(len(v) for v in self._inflight_writes.values())
            inflight_s = sum(len(v) for v in self._inflight_syncs.values())
            return {
                "read_workers": self._read_workers,
                "write_workers": self._write_workers,
                "reads_submitted": self._reads_submitted,
                "read_runs_issued": self._read_runs_issued,
                "writes_submitted": self._writes_submitted,
                "syncs_submitted": self._syncs_submitted,
                "bytes_read": self._bytes_read,
                "bytes_written": self._bytes_written,
                "read_write_waits": self._read_write_waits,
                "inflight_writes": inflight_w,
                "inflight_syncs": inflight_s,
            }

    def close(self, *, wait: bool = True) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
        self._write_pool.shutdown(wait=wait)
        self._read_pool.shutdown(wait=wait)

    def __enter__(self) -> "DirectIOScheduler":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close(wait=True)
