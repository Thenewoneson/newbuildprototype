"""Reader-aware superseded checkpoint generation pinning and reclamation.

All HorizonKV session savers (`gqa_cache`, `mla`, `delta_softmax`, `torch_mla`, `qwen4_hkv`)
stage replacement saves inside immutable `gen_<hex>/` subdirectories before atomically
replacing `meta.json` / `session_meta.json`. Without reclamation, repeated saves to the
same destination accumulate `N x` copies on disk even when no live reader holds older
generations.

This module provides:
- `SessionGenerationPin`: one lightweight refcounted reader pin per loaded session
  (1 in-process entry + at most 1 cross-process lock file under `<session_dir>/.hkv_pins/`
  shared across all layers of the session, costing at most 1 FD per open session).
- `reclaim_superseded_generations`: called right after `meta.json` / `session_meta.json`
  commits; deletes older `gen_*` directories and superseded root files that are NOT
  referenced by the new manifest and NOT pinned by any live reader (in-process or
  cross-process).
"""

from __future__ import annotations

import os
import shutil
import sys
import threading
import uuid
from pathlib import Path
from typing import Iterable, Optional

_IS_WINDOWS = sys.platform == "win32"
msvcrt = None
fcntl = None
if _IS_WINDOWS:
    try:
        import msvcrt  # type: ignore[assignment]
    except ImportError:
        msvcrt = None
else:
    try:
        import fcntl  # type: ignore[assignment]
    except ImportError:
        fcntl = None

_PIN_LOCK = threading.RLock()
_INPROC_PINS: dict[tuple[str, str], int] = {}
_PINS_DIR_NAME = ".hkv_pins"
_WRITER_LOCKS_GUARD = threading.Lock()
_WRITER_LOCKS: dict[str, threading.Lock] = {}
_O_BIN = getattr(os, "O_BINARY", 0)


class SessionWriterLock:
    """In-process + cross-process exclusive lock serializing manifest commit & reclamation per session_dir."""

    def __init__(self, session_dir: Path | str) -> None:
        self._sdir = Path(session_dir).resolve()
        self._key = str(self._sdir)
        self._lock_path = self._sdir / ".hkv_writer.lock"
        self._fd: int = -1
        with _WRITER_LOCKS_GUARD:
            lock = _WRITER_LOCKS.get(self._key)
            if lock is None:
                lock = threading.Lock()
                _WRITER_LOCKS[self._key] = lock
            self._tlock = lock

    def __enter__(self) -> "SessionWriterLock":
        self._tlock.acquire()
        try:
            self._sdir.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR | _O_BIN, 0o600)
            try:
                if _IS_WINDOWS:
                    if msvcrt is not None:
                        os.lseek(fd, 0, os.SEEK_SET)
                        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
                else:
                    if fcntl is not None:
                        fcntl.flock(fd, fcntl.LOCK_EX)
            except Exception:
                os.close(fd)
                raise
            self._fd = fd
        except Exception:
            self._tlock.release()
            raise
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            if self._fd >= 0:
                try:
                    _unlock_fd(self._fd)
                finally:
                    os.close(self._fd)
                    self._fd = -1
        finally:
            self._tlock.release()


def _try_lock_exclusive_nonblocking(fd: int) -> bool:
    """Try acquiring an exclusive non-blocking lock on byte 0 of `fd`."""
    try:
        if _IS_WINDOWS:
            if msvcrt is None:
                return True
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            if fcntl is None:
                return True
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _unlock_fd(fd: int) -> None:
    try:
        if _IS_WINDOWS:
            if msvcrt is None:
                return
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            if fcntl is None:
                return
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


def extract_generation_name(rel_paths: Iterable[str]) -> str:
    """Return `'gen_<id>'` if any relative path starts with a generation dir, else `''` (root)."""
    for rp in rel_paths:
        if not isinstance(rp, str) or not rp:
            continue
        norm = rp.replace("\\", "/").lstrip("./")
        first = norm.split("/", 1)[0]
        if first.startswith("gen_"):
            return first
    return ""


class SessionGenerationPin:
    """Refcounted reader pin shared across all layers of one loaded session (<= 1 FD)."""

    def __init__(
        self,
        session_dir: Path | str,
        gen_name: str = "",
        *,
        strict_cross_process: bool = False,
    ) -> None:
        self._sdir = Path(session_dir).resolve()
        self._gen_name = str(gen_name or "")
        self._key = (str(self._sdir), self._gen_name)
        self._refcount = 1
        self._fd: int = -1
        self._pin_path: Optional[Path] = None
        self._released = False

        with _PIN_LOCK:
            _INPROC_PINS[self._key] = _INPROC_PINS.get(self._key, 0) + 1

        # Cross-process pin file (best-effort for read-only readers; strict for writable staging)
        try:
            pins_dir = self._sdir / _PINS_DIR_NAME
            pins_dir.mkdir(parents=True, exist_ok=True)
            tag = self._gen_name if self._gen_name else "root"
            pin_path = pins_dir / f"{tag}.{os.getpid()}.{uuid.uuid4().hex[:8]}.pin"
            fd = os.open(str(pin_path), os.O_CREAT | os.O_RDWR | os.O_TRUNC | _O_BIN, 0o600)
            try:
                os.write(fd, b"1")
                if not _try_lock_exclusive_nonblocking(fd):
                    os.close(fd)
                    pin_path.unlink(missing_ok=True)
                    if strict_cross_process:
                        raise OSError(f"Failed to lock cross-process staging pin {pin_path}")
                else:
                    self._fd = fd
                    self._pin_path = pin_path
            except Exception:
                try:
                    os.close(fd)
                except OSError:
                    pass
                pin_path.unlink(missing_ok=True)
                if strict_cross_process:
                    raise
        except OSError:
            if strict_cross_process:
                self.release()
                raise

    def retain(self) -> "SessionGenerationPin":
        with _PIN_LOCK:
            if not self._released:
                self._refcount += 1
        return self

    def release(self) -> None:
        close_fd = -1
        unlink_path: Optional[Path] = None
        with _PIN_LOCK:
            if self._released:
                return
            self._refcount -= 1
            if self._refcount > 0:
                return
            self._released = True
            cur = _INPROC_PINS.get(self._key, 0)
            if cur <= 1:
                _INPROC_PINS.pop(self._key, None)
            else:
                _INPROC_PINS[self._key] = cur - 1
            close_fd = self._fd
            self._fd = -1
            unlink_path = self._pin_path
            self._pin_path = None

        if close_fd >= 0:
            _unlock_fd(close_fd)
            try:
                os.close(close_fd)
            except OSError:
                pass
        if unlink_path is not None:
            try:
                unlink_path.unlink(missing_ok=True)
            except OSError:
                pass
            try:
                unlink_path.parent.rmdir()
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            self.release()
        except Exception:
            pass


def _is_generation_pinned(resolved_sdir: Path, gen_name: str) -> bool:
    """Return True if `gen_name` (`''` for root) is pinned in-process or by another live process."""
    key = (str(resolved_sdir), gen_name)
    with _PIN_LOCK:
        if _INPROC_PINS.get(key, 0) > 0:
            return True

    pins_dir = resolved_sdir / _PINS_DIR_NAME
    if not pins_dir.is_dir():
        return False

    tag = gen_name if gen_name else "root"
    prefix = f"{tag}."
    try:
        entries = list(pins_dir.iterdir())
    except OSError:
        return True  # Conservative: keep generation if pin dir cannot be inspected

    for p in entries:
        if not (p.name.startswith(prefix) and p.name.endswith(".pin")):
            continue
        fd = -1
        try:
            fd = os.open(str(p), os.O_RDWR)
            if _try_lock_exclusive_nonblocking(fd):
                # Lock succeeded => owner process exited; stale pin file can be removed
                _unlock_fd(fd)
                os.close(fd)
                fd = -1
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
            else:
                # Another live process holds this pin
                return True
        except FileNotFoundError:
            continue
        except OSError:
            return True
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    return False


def reclaim_superseded_generations(
    session_dir: Path | str,
    *,
    active_gen: str,
    prev_root_files: Iterable[str] = (),
    keep_rel_paths: Iterable[str] = (),
) -> int:
    """Delete unpinned superseded `gen_*` dirs and root-level files after an atomic manifest flip.

    Returns the number of removed directories/files. Never removes `active_gen`, any path in
    `keep_rel_paths`, or any generation with an active in-process or cross-process reader pin.
    """
    sdir = Path(session_dir).resolve()
    if not sdir.is_dir():
        return 0
    keep_norm = {
        rp.replace("\\", "/").lstrip("./")
        for rp in keep_rel_paths
        if isinstance(rp, str) and rp
    }
    removed = 0

    # 1. Reclaim any superseded gen_* directories with zero active reader pins
    try:
        children = list(sdir.iterdir())
    except OSError:
        children = []
    for child in children:
        if not (child.is_dir() and child.name.startswith("gen_")):
            continue
        if child.name == active_gen:
            continue
        if _is_generation_pinned(sdir, child.name):
            continue
        try:
            shutil.rmtree(child, ignore_errors=False)
            removed += 1
        except OSError:
            shutil.rmtree(child, ignore_errors=True)

    # 2. Reclaim superseded root-level data files from generation 0 when active_gen is gen_*
    if active_gen and prev_root_files and not _is_generation_pinned(sdir, ""):
        dirs_to_prune: set[Path] = set()
        for rp in prev_root_files:
            if not isinstance(rp, str) or not rp:
                continue
            norm = rp.replace("\\", "/").lstrip("./")
            if not norm or norm.startswith("gen_") or norm in keep_norm:
                continue
            if norm in ("meta.json", "session_meta.json"):
                continue
            try:
                target = (sdir / norm).resolve()
                target.relative_to(sdir)
            except Exception:
                continue
            if target.is_file():
                try:
                    target.unlink(missing_ok=True)
                    removed += 1
                    if target.parent != sdir:
                        dirs_to_prune.add(target.parent)
                except OSError:
                    pass
        for d in sorted(dirs_to_prune, key=lambda x: len(x.parts), reverse=True):
            try:
                d.rmdir()
            except OSError:
                pass

    # Clean up empty pins dir if no readers remain
    pins_dir = sdir / _PINS_DIR_NAME
    if pins_dir.is_dir():
        try:
            pins_dir.rmdir()
        except OSError:
            pass
    return removed
