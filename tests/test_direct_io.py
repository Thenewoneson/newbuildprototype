"""Unit tests for Linux O_DIRECT NVMe I/O and AsyncDirectPrefetcher."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from horizonkv.direct_io import (
    SECTOR_SIZE,
    AsyncDirectPrefetcher,
    DirectIOFile,
    DirectIOScheduler,
    coalesce_spans,
    supports_o_direct,
)

# DirectIOFile.pread/pwrite now work on Windows via an independent-handle
# emulation (no os.pread/os.pwrite there), so the round-trip, RMW, async
# prefetch, and EOF tests run everywhere. The O_DIRECT-specific assertions
# still self-gate via supports_o_direct()/is_o_direct (False on Windows).


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_aligned_roundtrip(tmp_path: Path, use_o_direct: bool) -> None:
    p = tmp_path / f"aligned_{use_o_direct}.bin"
    payload = bytes((i * 31 + 7) % 251 for i in range(SECTOR_SIZE * 4))
    with DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f:
        if use_o_direct:
            assert f.is_o_direct == supports_o_direct(tmp_path)
        else:
            assert f.is_o_direct is False
        assert f.pwrite(payload, 0) == len(payload)
        assert f.pread(len(payload), 0) == payload
        assert f.pread(1024, 512) == payload[512 : 512 + 1024]
    assert os.stat(p).st_size == len(payload)


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_unaligned_rmw_preserves_neighbors(tmp_path: Path, use_o_direct: bool) -> None:
    p = tmp_path / f"unaligned_{use_o_direct}.bin"
    base = bytearray(b"A" * (SECTOR_SIZE * 2))
    patch = b"HorizonKV-O_DIRECT-Patch!"
    off = SECTOR_SIZE - 7  # straddles sector boundary

    with DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f:
        f.pwrite(base, 0)
        f.pwrite(patch, off)
        base[off : off + len(patch)] = patch
        assert f.pread(len(base), 0) == bytes(base)
        assert f.pread(len(patch), off) == patch
    assert os.stat(p).st_size == len(base)


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_exact_eof_and_physical_size(tmp_path: Path, use_o_direct: bool) -> None:
    p = tmp_path / f"small_{use_o_direct}.bin"
    data = b"0123456789abcdef"  # 16 bytes (unaligned)
    with DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f:
        f.pwrite(data, 0)
        assert f.logical_size == len(data)
        with pytest.raises(EOFError):
            f.pread(1, len(data))

    # Physical file size on disk must match logical size (no 4 KiB trailing zero padding)
    assert os.stat(p).st_size == len(data)

    with DirectIOFile(p, read_only=True, use_o_direct=use_o_direct) as f:
        assert f.logical_size == len(data)
        assert f.pread(len(data), 0) == data
        assert f.pread(0, 0) == b""
        with pytest.raises(PermissionError):
            f.pwrite(b"x", 0)
        with pytest.raises(EOFError):
            f.pread(1, len(data))


def test_async_direct_prefetcher_batch(tmp_path: Path) -> None:
    p = tmp_path / "prefetch.bin"
    blocks = [bytes([(b * 13 + i) % 256 for i in range(SECTOR_SIZE)]) for b in range(8)]
    with DirectIOFile(p, truncate=True, use_o_direct=True) as f:
        for idx, blk in enumerate(blocks):
            f.pwrite(blk, idx * SECTOR_SIZE)

        spans = [(idx * SECTOR_SIZE + 17, 256) for idx in (0, 3, 5, 7)]
        with AsyncDirectPrefetcher(max_workers=4) as pre:
            fut = pre.submit_batch(f, spans)
            results = fut.result(timeout=10.0)

        assert len(results) == len(spans)
        for idx, res in zip((0, 3, 5, 7), results):
            assert res == blocks[idx][17 : 17 + 256]


def test_supports_o_direct_probe_leaves_sentinel_intact(tmp_path: Path) -> None:
    sentinel = tmp_path / f".hkv_odirect_probe_{os.getpid()}"
    sentinel.write_bytes(b"keep-me")
    _ = supports_o_direct(tmp_path)
    assert sentinel.read_bytes() == b"keep-me"
    # Only our sentinel should remain (unique probe file cleaned up)
    assert [p.name for p in tmp_path.glob(".hkv_odirect_probe_*")] == [sentinel.name]


def test_direct_io_runtime_fallback_preserves_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import errno
    import horizonkv.direct_io as dio_mod

    p = tmp_path / "fallback_size.bin"
    data = b"0123456789abcdef"  # 16 bytes
    with DirectIOFile(p, truncate=True, use_o_direct=True) as f:
        f.pwrite(data, 0)
        if f.is_o_direct:
            def _raise_einval(*args, **kwargs):
                raise OSError(errno.EINVAL, "simulated runtime EINVAL")

            monkeypatch.setattr(dio_mod.os, "preadv", _raise_einval)
            assert f.pread(len(data), 0) == data
            assert f.is_o_direct is False

    assert os.stat(p).st_size == len(data)


def test_direct_io_buffer_pool_reuses_and_grows(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys
    import horizonkv.direct_io as dio_mod

    if not sys.platform.startswith("linux"):
        pytest.skip("anonymous mmap O_DIRECT buffer pool is Linux-only")

    # Reset thread-local buffer on current thread so allocation counts are deterministic
    prev_buf = getattr(dio_mod._TLS_ODIRECT, "buf", None)
    if prev_buf is not None and not getattr(prev_buf, "closed", False):
        prev_buf.close()
    dio_mod._TLS_ODIRECT.buf = None
    dio_mod._TLS_ODIRECT.cap = 0
    dio_mod._TLS_ODIRECT.in_use = False

    alloc_sizes: list[int] = []
    orig_alloc = dio_mod._alloc_aligned

    def _counting_alloc(sz: int):
        alloc_sizes.append(sz)
        return orig_alloc(sz)

    monkeypatch.setattr(dio_mod, "_alloc_aligned", _counting_alloc)

    # Multiple borrows within 256 KiB allocate once and reuse the exact same mmap object
    with dio_mod._borrow_aligned(4096, pooled=True) as b1:
        id1 = id(b1)
        assert len(b1) >= 256 * 1024
    with dio_mod._borrow_aligned(132 * 1024, pooled=True) as b2:
        assert id(b2) == id1
    assert len(alloc_sizes) == 1

    # Exceeding capacity grows geometrically once, then reuses again
    with dio_mod._borrow_aligned(300 * 1024, pooled=True) as b3:
        id3 = id(b3)
        assert len(b3) >= 512 * 1024
    with dio_mod._borrow_aligned(400 * 1024, pooled=True) as b4:
        assert id(b4) == id3
    assert len(alloc_sizes) == 2

    # Re-entrant borrow must allocate an independent one-shot buffer without clobbering outer
    with dio_mod._borrow_aligned(4096, pooled=True) as outer:
        outer[:4] = b"OUTR"
        with dio_mod._borrow_aligned(4096, pooled=True) as inner:
            assert id(inner) != id(outer)
            inner[:4] = b"INNR"
        assert outer[:4] == b"OUTR"
    assert len(alloc_sizes) == 3

    # pooled=False bypasses the pool and closes after exit
    with dio_mod._borrow_aligned(8192, pooled=False) as unpooled:
        assert id(unpooled) != id3
    assert unpooled.closed
    assert len(alloc_sizes) == 4


def test_direct_io_concurrent_pooled_reads_match_payload(tmp_path: Path) -> None:
    import concurrent.futures

    p = tmp_path / "concurrent_pool.bin"
    total_bytes = 512 * 1024
    payload = bytes(((i * 73 + (i >> 8) * 19) & 0xFF) for i in range(total_bytes))

    with DirectIOFile(p, truncate=True, use_o_direct=True, use_buffer_pool=True) as f:
        assert f.pwrite(payload, 0) == total_bytes
        f.fdatasync()

        spans = [
            ((k * 4099) % (total_bytes - 135168), sz)
            for k, sz in enumerate([4096, 16384, 65536, 135168, 777, 131072] * 16)
        ]

        def _check(off: int, sz: int) -> bool:
            return f.pread(sz, off) == payload[off : off + sz]

        with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
            futs = [pool.submit(_check, off, sz) for off, sz in spans]
            assert all(fut.result(timeout=15.0) for fut in futs)


def test_coalesce_spans_merges_adjacent_overlapping_and_preserves_order() -> None:
    spans = [
        (8192, 4096),   # idx 0 (adjacent to idx 2)
        (0, 0),         # idx 1 (empty)
        (4096, 4096),   # idx 2
        (6144, 4096),   # idx 3 (overlaps idx 2 and idx 0)
        (32768, 2048),  # idx 4 (disjoint)
        (34816, 2048),  # idx 5 (adjacent to idx 4)
        (4096, 4096),   # idx 6 (duplicate of idx 2)
    ]
    runs = coalesce_spans(spans, max_coalesce_bytes=16384, max_gap_bytes=0)
    assert len(runs) == 2
    assert runs[0][0] == 4096 and runs[0][1] == 8192
    assert runs[1][0] == 32768 and runs[1][1] == 4096

    # Reconstruct exact byte slices from synthetic backing data
    backing = bytes((i * 29 + 3) & 0xFF for i in range(65536))
    rebuilt = [b""] * len(spans)
    for run_off, run_sz, slices in runs:
        chunk = backing[run_off : run_off + run_sz]
        for orig_idx, rel_off, length in slices:
            rebuilt[orig_idx] = chunk[rel_off : rel_off + length]
    for idx, (off, sz) in enumerate(spans):
        assert rebuilt[idx] == backing[off : off + sz]

    # Sector-aligned merging combines spans inside the same 4 KiB sector
    same_sector = [(100, 128), (512, 128)]
    assert len(coalesce_spans(same_sector, align_sectors=False)) == 2
    assert len(coalesce_spans(same_sector, align_sectors=True)) == 1

    # Gap bridging + max_coalesce_bytes cap + oversized single span preserved
    gapped = [(0, 4096), (6144, 4096), (12288, 4096)]
    assert len(coalesce_spans(gapped, max_gap_bytes=2048, max_coalesce_bytes=16384)) == 1
    assert len(coalesce_spans(gapped, max_gap_bytes=2048, max_coalesce_bytes=10240)) == 2
    oversized = coalesce_spans([(0, 32768)], max_coalesce_bytes=4096)
    assert len(oversized) == 1 and oversized[0][:2] == (0, 32768)

    with pytest.raises(ValueError):
        coalesce_spans([(-1, 16)])
    with pytest.raises(ValueError):
        coalesce_spans([(0, -4)])
    with pytest.raises(ValueError):
        coalesce_spans([(0, 16)], max_coalesce_bytes=0)


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_async_direct_prefetcher_coalesces_and_never_deadlocks(
    tmp_path: Path, use_o_direct: bool
) -> None:
    p = tmp_path / f"coalesce_{use_o_direct}.bin"
    payload = bytes(((i * 41 + (i >> 7) * 13) & 0xFF) for i in range(SECTOR_SIZE * 16))
    with DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f:
        f.pwrite(payload, 0)
        f.fdatasync()

        # 8 adjacent 4 KiB spans in shuffled order + 1 zero-length span -> 1 coalesced pread
        spans = [(idx * SECTOR_SIZE, SECTOR_SIZE) for idx in (5, 2, 7, 0, 4, 1, 6, 3)]
        spans.append((0, 0))
        pread_calls = 0
        orig_pread = f.pread

        def _counting_pread(size: int, offset: int, *, drop_cache: bool = True) -> bytes:
            nonlocal pread_calls
            pread_calls += 1
            return orig_pread(size, offset, drop_cache=drop_cache)

        f.pread = _counting_pread  # type: ignore[method-assign]
        try:
            with AsyncDirectPrefetcher(max_workers=2) as pre:
                res = pre.submit_batch(f, spans, coalesce=True).result(timeout=10.0)
                assert pread_calls == 1
                for (off, sz), got in zip(spans, res):
                    assert got == payload[off : off + sz]

                # Regression: 12 concurrent multi-span submit_batch calls on a 2-worker pool
                # must never deadlock (previously _gather occupied pool workers).
                futs = [
                    pre.submit_batch(
                        f,
                        [((k % 8) * SECTOR_SIZE, 1024), (((k % 8) + 8) * SECTOR_SIZE, 1024)],
                        coalesce=False,
                    )
                    for k in range(12)
                ]
                for k, fut in enumerate(futs):
                    got_a, got_b = fut.result(timeout=10.0)
                    s0 = (k % 8) * SECTOR_SIZE
                    s1 = ((k % 8) + 8) * SECTOR_SIZE
                    assert got_a == payload[s0 : s0 + 1024]
                    assert got_b == payload[s1 : s1 + 1024]

                # Error propagation waits for sibling runs and raises EOFError cleanly
                bad_fut = pre.submit_batch(
                    f,
                    [(0, SECTOR_SIZE), (len(payload), SECTOR_SIZE)],
                    coalesce=False,
                )
                with pytest.raises(EOFError):
                    bad_fut.result(timeout=10.0)
        finally:
            f.pread = orig_pread  # type: ignore[method-assign]


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_scheduler_reads_bypass_blocked_writes(
    tmp_path: Path, use_o_direct: bool
) -> None:
    import threading

    p_read = tmp_path / f"sched_r_{use_o_direct}.bin"
    p_write = tmp_path / f"sched_w_{use_o_direct}.bin"
    data_r = bytes(((i * 53 + 11) & 0xFF) for i in range(SECTOR_SIZE * 8))
    data_w0 = bytes(((i * 19 + 5) & 0xFF) for i in range(SECTOR_SIZE * 8))
    data_w1 = bytes(((i * 23 + 7) & 0xFF) for i in range(SECTOR_SIZE * 2))

    with (
        DirectIOFile(p_read, truncate=True, use_o_direct=use_o_direct) as fr,
        DirectIOFile(p_write, truncate=True, use_o_direct=use_o_direct) as fw,
    ):
        fr.pwrite(data_r, 0)
        fr.fdatasync()
        fw.pwrite(data_w0, 0)
        fw.fdatasync()

        write_started = threading.Event()
        release_write = threading.Event()
        orig_pwrite = fw.pwrite

        def _gated_pwrite(data, offset: int, *, drop_cache: bool = True) -> int:
            write_started.set()
            assert release_write.wait(timeout=10.0)
            return orig_pwrite(data, offset, drop_cache=drop_cache)

        fw.pwrite = _gated_pwrite  # type: ignore[method-assign]
        try:
            with DirectIOScheduler(read_workers=4, write_workers=1) as sched:
                # Queue a blocked write at [4*SECTOR, 6*SECTOR) on fw
                wf = sched.submit_write(fw, data_w1, 4 * SECTOR_SIZE)
                assert write_started.wait(timeout=5.0)

                # Concurrent reads on fr AND on a non-overlapping region [0, 2*SECTOR) of fw
                # MUST finish immediately while the write worker is still blocked.
                rf_other = [
                    sched.submit_read(fr, SECTOR_SIZE * 2, i * SECTOR_SIZE * 2)
                    for i in range(4)
                ]
                rf_same_disjoint = sched.submit_read_batch(
                    fw,
                    [(0, SECTOR_SIZE), (SECTOR_SIZE, SECTOR_SIZE)],
                    coalesce=True,
                )

                for i, rf in enumerate(rf_other):
                    assert rf.result(timeout=5.0) == data_r[i * SECTOR_SIZE * 2 : (i + 1) * SECTOR_SIZE * 2]
                got_disjoint = rf_same_disjoint.result(timeout=5.0)
                assert got_disjoint == [data_w0[:SECTOR_SIZE], data_w0[SECTOR_SIZE : 2 * SECTOR_SIZE]]
                assert not wf.done()
                assert sched.stats()["read_write_waits"] == 0

                release_write.set()
                assert wf.result(timeout=5.0) == len(data_w1)
                sched.submit_fdatasync(fw).result(timeout=5.0)
                sched.flush_writes(fw)
        finally:
            release_write.set()
            fw.pwrite = orig_pwrite  # type: ignore[method-assign]


@pytest.mark.parametrize("use_o_direct", [True, False])
def test_direct_io_scheduler_ryow_hazard_and_error_recovery(
    tmp_path: Path, use_o_direct: bool
) -> None:
    import threading

    p = tmp_path / f"sched_ryow_{use_o_direct}.bin"
    p_ro = tmp_path / f"sched_ro_{use_o_direct}.bin"
    base = bytearray(b"O" * (SECTOR_SIZE * 4))
    mutable_patch = bytearray(bytes(((i * 37 + 9) & 0xFF) for i in range(SECTOR_SIZE)))
    expected_patch = bytes(mutable_patch)

    with DirectIOFile(p_ro, truncate=True, use_o_direct=use_o_direct) as f_init:
        f_init.pwrite(b"R" * SECTOR_SIZE, 0)

    with (
        DirectIOFile(p, truncate=True, use_o_direct=use_o_direct) as f,
        DirectIOFile(p_ro, read_only=True, use_o_direct=use_o_direct) as fro,
    ):
        f.pwrite(base, 0)
        f.fdatasync()

        write_started = threading.Event()
        release_write = threading.Event()
        orig_pwrite = f.pwrite

        def _gated_pwrite(data, offset: int, *, drop_cache: bool = True) -> int:
            write_started.set()
            assert release_write.wait(timeout=10.0)
            return orig_pwrite(data, offset, drop_cache=drop_cache)

        f.pwrite = _gated_pwrite  # type: ignore[method-assign]
        try:
            with DirectIOScheduler(read_workers=4, write_workers=1) as sched:
                wf = sched.submit_write(f, mutable_patch, SECTOR_SIZE, copy_mutable=True)
                # Mutate caller buffer immediately: scheduler snapshot must stay intact
                mutable_patch[:] = b"\x00" * len(mutable_patch)
                assert write_started.wait(timeout=5.0)

                # Non-overlapping read finishes before gate; overlapping read waits for wf
                r_clean = sched.submit_read(f, SECTOR_SIZE, 0)
                r_overlap = sched.submit_read(f, SECTOR_SIZE, SECTOR_SIZE)
                assert r_clean.result(timeout=5.0) == b"O" * SECTOR_SIZE
                assert not r_overlap.done()

                release_write.set()
                assert wf.result(timeout=5.0) == SECTOR_SIZE
                assert r_overlap.result(timeout=5.0) == expected_patch
                assert sched.stats()["read_write_waits"] == 1

                # Failed write retires cleanly without wedging scheduler or flush_writes
                bad_w = sched.submit_write(fro, b"X" * SECTOR_SIZE, 0)
                with pytest.raises(PermissionError):
                    bad_w.result(timeout=5.0)
                assert sched.stats()["inflight_writes"] == 0
                assert sched.submit_read(fro, SECTOR_SIZE, 0).result(timeout=5.0) == b"R" * SECTOR_SIZE
        finally:
            release_write.set()
            f.pwrite = orig_pwrite  # type: ignore[method-assign]
