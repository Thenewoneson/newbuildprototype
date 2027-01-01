"""Zero-dependency ctypes bridge & on-demand Zig builder for HorizonKV's native Zig/SIMD/AEAD engine.

Compiles `horizonkv/_native/hkv_native.zig` via `zig build-lib -dynamic -OReleaseFast` (sharing the
exact same Zig source & hardware `std.crypto.aead.aes_gcm.Aes256Gcm` + `@Vector` SIMD core with
TensorFold), and transparently falls back to pure Python/NumPy/`cryptography` if `zig` is not
installed on the machine.
"""

from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

_LOCK = threading.Lock()
_LIB: Optional[ctypes.CDLL] = None
_LOADED = False
_HAS_AEAD = False
_HAS_SIMD = False
_LIB_PATH: Optional[Path] = None

_NATIVE_DIR = Path(__file__).resolve().parent / "_native"
_SRC_FILE = _NATIVE_DIR / "hkv_native.zig"
_HAS_RADIX = False
_HAS_WHT = False
_HAS_EPS = False


def _latest_src_mtime() -> float:
    m = 0.0
    if _NATIVE_DIR.is_dir():
        for p in _NATIVE_DIR.glob("*.zig"):
            try:
                mt = p.stat().st_mtime
                if mt > m:
                    m = mt
            except OSError:
                pass
    return m


def _find_zig() -> Optional[str]:
    env_zig = os.environ.get("ZIG", "").strip()
    if env_zig and Path(env_zig).is_file():
        return env_zig
    found = shutil.which("zig")
    if found:
        return found
    for cand in (
        Path.home() / "bin" / "zig",
        Path("/opt/homebrew/bin/zig"),
        Path("/usr/local/bin/zig"),
    ):
        if cand.is_file():
            return str(cand)
    return None


def _lib_filename() -> str:
    if sys.platform == "darwin":
        return "libhkv_native.dylib"
    if os.name == "nt":
        return "hkv_native.dll"
    return "libhkv_native.so"


def _default_native_score_threads() -> int:
    """Choose a conservative scoring fan-out within affinity and visible cgroup-v2 limits."""
    cpu_limits: list[int] = []
    affinity = getattr(os, "sched_getaffinity", None)
    if callable(affinity):
        try:
            affinity_count = len(affinity(0))
            if affinity_count > 0:
                cpu_limits.append(affinity_count)
        except OSError:
            pass

    process_cpu_count = getattr(os, "process_cpu_count", None)
    try:
        process_count = process_cpu_count() if callable(process_cpu_count) else os.cpu_count()
        if process_count is not None and process_count > 0:
            cpu_limits.append(int(process_count))
    except OSError:
        pass

    if sys.platform.startswith("linux"):
        try:
            quota_text = Path("/sys/fs/cgroup/cpu.max").read_text(encoding="ascii").strip()
            quota, period = quota_text.split()
            if quota != "max":
                quota_us = int(quota)
                period_us = int(period)
                if quota_us > 0 and period_us > 0:
                    cpu_limits.append(max(1, quota_us // period_us))
        except (OSError, ValueError):
            pass

    return min(8, max(1, min(cpu_limits, default=1)))


def _default_lib_paths() -> list[Path]:
    name = _lib_filename()
    arch = platform.machine() or "unknown"
    return [
        _NATIVE_DIR / name,
        Path.home() / ".cache" / "horizonkv" / f"zig_native_v060_{sys.platform}_{arch}" / name,
    ]


def build_native(output_path: Optional[Path] = None, *, force: bool = False) -> Optional[Path]:
    """Compile `horizonkv/_native/hkv_native.zig` into a shared library using `zig build-lib`."""
    if not _SRC_FILE.is_file():
        return None
    zig = _find_zig()
    if not zig:
        return None

    if output_path is not None:
        target = Path(output_path)
    else:
        cand = _NATIVE_DIR / _lib_filename()
        if os.access(str(_NATIVE_DIR), os.W_OK):
            target = cand
        else:
            arch = platform.machine() or "unknown"
            target = Path.home() / ".cache" / "horizonkv" / f"zig_native_v060_{sys.platform}_{arch}" / _lib_filename()

    if target.is_file() and not force:
        try:
            if target.stat().st_mtime >= _latest_src_mtime():
                return target
        except OSError:
            pass

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = target.with_name(f"hkv_native_tmp_{os.getpid()}_{uuid.uuid4().hex[:8]}{target.suffix}")
    cmd = [
        zig,
        "build-lib",
        "-dynamic",
        "-OReleaseFast",
        "-mcpu=native",
        "-lc",
        f"-femit-bin={tmp_out}",
        str(_SRC_FILE),
    ]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
        if res.returncode != 0 or not tmp_out.is_file():
            tmp_out.unlink(missing_ok=True)
            return None
        os.replace(str(tmp_out), str(target))
        return target
    except Exception:
        tmp_out.unlink(missing_ok=True)
        return None


def _configure_signatures(lib: ctypes.CDLL) -> None:
    lib.hkv_native_version.argtypes = []
    lib.hkv_native_version.restype = ctypes.c_int

    lib.hkv_has_simd.argtypes = []
    lib.hkv_has_simd.restype = ctypes.c_int

    lib.hkv_has_aead.argtypes = []
    lib.hkv_has_aead.restype = ctypes.c_int

    lib.hkv_aead_encrypt_records.argtypes = [
        ctypes.c_void_p,  # key32
        ctypes.c_void_p,  # aad_prefix
        ctypes.c_size_t,  # aad_prefix_len
        ctypes.c_uint32,  # epoch
        ctypes.c_uint64,  # start_idx
        ctypes.c_size_t,  # count
        ctypes.c_size_t,  # plain_rec_bytes
        ctypes.c_void_p,  # in_plain
        ctypes.c_void_p,  # out_enc
        ctypes.c_int,     # num_threads
    ]
    lib.hkv_aead_encrypt_records.restype = ctypes.c_int

    lib.hkv_aead_decrypt_records.argtypes = [
        ctypes.c_void_p,  # key32
        ctypes.c_void_p,  # aad_prefix
        ctypes.c_size_t,  # aad_prefix_len
        ctypes.c_uint32,  # max_epoch
        ctypes.c_void_p,  # floor_cuts
        ctypes.c_void_p,  # floor_eps
        ctypes.c_size_t,  # n_floors
        ctypes.c_uint64,  # span_start_idx
        ctypes.c_size_t,  # span_count
        ctypes.c_void_p,  # rel_indices
        ctypes.c_size_t,  # out_count
        ctypes.c_size_t,  # plain_rec_bytes
        ctypes.c_void_p,  # in_enc
        ctypes.c_void_p,  # out_plain
        ctypes.c_int,     # num_threads
        ctypes.POINTER(ctypes.c_uint64),  # out_failed_rec_id
    ]
    lib.hkv_aead_decrypt_records.restype = ctypes.c_int

    lib.hkv_pread_parallel.argtypes = [
        ctypes.c_int,     # fd
        ctypes.c_void_p,  # out_buf
        ctypes.c_size_t,  # length
        ctypes.c_int64,   # offset
        ctypes.c_int,     # num_threads
    ]
    lib.hkv_pread_parallel.restype = ctypes.c_int

    lib.hkv_dcbox_score_mla.argtypes = [
        ctypes.c_void_p,  # qc
        ctypes.c_void_p,  # qpe
        ctypes.c_int,     # nq
        ctypes.c_int,     # d_c
        ctypes.c_int,     # d_pe
        ctypes.c_void_p,  # raw_boxes
        ctypes.c_size_t,  # rec_stride
        ctypes.c_size_t,  # n_boxes
        ctypes.c_void_p,  # out_ub
        ctypes.c_void_p,  # out_mid
        ctypes.c_int,     # num_threads
    ]
    lib.hkv_dcbox_score_mla.restype = ctypes.c_int

    lib.hkv_sbox_score_qwen4.argtypes = [
        ctypes.c_void_p,  # q_f
        ctypes.c_int,     # H_idx
        ctypes.c_int,     # Di
        ctypes.c_void_p,  # raw_sboxes
        ctypes.c_size_t,  # rec_stride
        ctypes.c_size_t,  # n_sboxes
        ctypes.c_float,   # inv_sq
        ctypes.c_void_p,  # out_ub
        ctypes.c_void_p,  # out_mid
    ]
    lib.hkv_sbox_score_qwen4.restype = ctypes.c_int

    if hasattr(lib, "hkv_radix_abi_version"):
        lib.hkv_radix_abi_version.argtypes = []
        lib.hkv_radix_abi_version.restype = ctypes.c_int

        lib.hkv_radix_root_key.argtypes = [
            ctypes.c_uint32,  # format_version
            ctypes.c_uint32,  # page_tokens
            ctypes.c_void_p,  # model_fp32
            ctypes.c_void_p,  # schema_hash32
            ctypes.c_void_p,  # out_key32
        ]
        lib.hkv_radix_root_key.restype = ctypes.c_int

        lib.hkv_radix_chain_key.argtypes = [
            ctypes.c_void_p,  # parent_key32
            ctypes.c_void_p,  # token_ids (u32*)
            ctypes.c_size_t,  # n_tokens
            ctypes.c_void_p,  # out_key32
        ]
        lib.hkv_radix_chain_key.restype = ctypes.c_int

        lib.hkv_radix_chain_pages.argtypes = [
            ctypes.c_void_p,  # root_key32
            ctypes.c_void_p,  # token_ids (u32*)
            ctypes.c_size_t,  # n_tokens
            ctypes.c_uint32,  # page_tokens
            ctypes.c_void_p,  # out_keys32
            ctypes.c_size_t,  # max_pages
        ]
        lib.hkv_radix_chain_pages.restype = ctypes.c_ssize_t

        lib.hkv_radix_encode_header.argtypes = [
            ctypes.c_void_p,  # header_out160
            ctypes.c_uint32,  # format_version
            ctypes.c_uint32,  # page_tokens
            ctypes.c_uint32,  # n_tokens
            ctypes.c_uint32,  # flags
            ctypes.c_uint32,  # depth_pages
            ctypes.c_uint64,  # prefix_tokens
            ctypes.c_uint64,  # kv_bytes
            ctypes.c_uint64,  # index_bytes
            ctypes.c_uint64,  # recurrent_bytes
            ctypes.c_void_p,  # node_key32
            ctypes.c_void_p,  # parent_key32
            ctypes.c_void_p,  # payload
            ctypes.c_size_t,  # payload_len
        ]
        lib.hkv_radix_encode_header.restype = ctypes.c_int

        lib.hkv_radix_verify_record.argtypes = [
            ctypes.c_void_p,  # record
            ctypes.c_size_t,  # record_len
            ctypes.c_void_p,  # expected_node_key32 (nullable)
            ctypes.POINTER(ctypes.c_uint32),  # out_page_tokens
            ctypes.POINTER(ctypes.c_uint32),  # out_n_tokens
            ctypes.POINTER(ctypes.c_uint32),  # out_flags
            ctypes.POINTER(ctypes.c_uint32),  # out_depth_pages
            ctypes.POINTER(ctypes.c_uint64),  # out_prefix_tokens
            ctypes.POINTER(ctypes.c_uint64),  # out_kv_bytes
            ctypes.POINTER(ctypes.c_uint64),  # out_index_bytes
            ctypes.POINTER(ctypes.c_uint64),  # out_recurrent_bytes
            ctypes.c_void_p,  # out_node_key32
            ctypes.c_void_p,  # out_parent_key32
        ]
        lib.hkv_radix_verify_record.restype = ctypes.c_int

        lib.hkv_radix_score_xq_bounds.argtypes = [
            ctypes.c_void_p,  # q_f
            ctypes.c_int,     # h_idx
            ctypes.c_int,     # di
            ctypes.c_void_p,  # raw_xq
            ctypes.c_size_t,  # rec_stride
            ctypes.c_size_t,  # n_keys
            ctypes.c_double,  # inv_sq
            ctypes.c_void_p,  # out_lo
            ctypes.c_void_p,  # out_hi
        ]
        lib.hkv_radix_score_xq_bounds.restype = ctypes.c_int

    if hasattr(lib, "hkv_wht_abi_version"):
        lib.hkv_wht_abi_version.argtypes = []
        lib.hkv_wht_abi_version.restype = ctypes.c_int

        lib.hkv_wht_rht_forward.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
        lib.hkv_wht_rht_forward.restype = ctypes.c_int

        lib.hkv_wht_rht_inverse.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint64]
        lib.hkv_wht_rht_inverse.restype = ctypes.c_int

        lib.hkv_wht_quantize_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_int,
            ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_size_t,
        ]
        lib.hkv_wht_quantize_batch.restype = ctypes.c_int

        lib.hkv_wht_dequantize_batch.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_void_p,
        ]
        lib.hkv_wht_dequantize_batch.restype = ctypes.c_int

        lib.hkv_wht_score_keys.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_int, ctypes.c_uint64, ctypes.c_int, ctypes.c_uint64, ctypes.c_void_p,
        ]
        lib.hkv_wht_score_keys.restype = ctypes.c_int

    if hasattr(lib, "hkv_eps_abi_version"):
        lib.hkv_eps_abi_version.argtypes = []
        lib.hkv_eps_abi_version.restype = ctypes.c_int

        lib.hkv_eps_score_moment_boxes.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t,
            ctypes.c_size_t, ctypes.c_double, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.hkv_eps_score_moment_boxes.restype = ctypes.c_int

        lib.hkv_eps_accumulate_value_residual.argtypes = [
            ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
        ]
        lib.hkv_eps_accumulate_value_residual.restype = ctypes.c_int


def _load_once() -> Optional[ctypes.CDLL]:
    global _LIB, _LOADED, _HAS_AEAD, _HAS_SIMD, _HAS_RADIX, _HAS_WHT, _HAS_EPS, _LIB_PATH
    if _LOADED:
        return _LIB
    with _LOCK:
        if _LOADED:
            return _LIB
        if os.environ.get("HKV_DISABLE_NATIVE", "").strip().lower() in ("1", "true", "yes"):
            _LOADED = True
            return None
        cand_path: Optional[Path] = None
        src_mtime = _latest_src_mtime()
        for p in _default_lib_paths():
            if p.is_file():
                try:
                    if (src_mtime == 0.0) or (p.stat().st_mtime >= src_mtime):
                        cand_path = p
                        break
                except OSError:
                    pass
        if cand_path is None:
            cand_path = build_native()
        if cand_path is not None:
            try:
                lib = ctypes.CDLL(str(cand_path))
                _configure_signatures(lib)
                if int(lib.hkv_native_version()) >= 400:
                    _LIB = lib
                    _LIB_PATH = cand_path
                    _HAS_SIMD = bool(lib.hkv_has_simd())
                    _HAS_AEAD = bool(lib.hkv_has_aead())
                    _HAS_RADIX = bool(
                        hasattr(lib, "hkv_radix_abi_version") and int(lib.hkv_radix_abi_version()) >= 1
                    )
                    _HAS_WHT = bool(
                        hasattr(lib, "hkv_wht_abi_version") and int(lib.hkv_wht_abi_version()) >= 1
                    )
                    _HAS_EPS = bool(
                        hasattr(lib, "hkv_eps_abi_version") and int(lib.hkv_eps_abi_version()) >= 1
                    )
            except Exception:
                _LIB = None
                _HAS_AEAD = False
                _HAS_SIMD = False
                _HAS_RADIX = False
                _HAS_WHT = False
                _HAS_EPS = False
        _LOADED = True
        return _LIB


def native_available() -> bool:
    return _load_once() is not None


def native_aead_available() -> bool:
    _load_once()
    return _LIB is not None and _HAS_AEAD


def native_info() -> dict[str, Any]:
    lib = _load_once()
    return {
        "loaded": lib is not None,
        "backend": "zig" if lib is not None else "python",
        "version": int(lib.hkv_native_version()) if lib is not None else 0,
        "simd": bool(_HAS_SIMD),
        "aead": bool(_HAS_AEAD),
        "radix": bool(_HAS_RADIX),
        "radix_abi": int(lib.hkv_radix_abi_version()) if (lib is not None and _HAS_RADIX) else 0,
        "wht": bool(_HAS_WHT),
        "wht_abi": int(lib.hkv_wht_abi_version()) if (lib is not None and _HAS_WHT) else 0,
        "eps": bool(_HAS_EPS),
        "eps_abi": int(lib.hkv_eps_abi_version()) if (lib is not None and _HAS_EPS) else 0,
        "path": str(_LIB_PATH) if _LIB_PATH is not None else None,
    }


def _ptr_from_bytes_or_buf(buf: bytes | bytearray | memoryview | np.ndarray) -> tuple[Any, int, int]:
    """Return `(keep_alive_ref, data_ptr, nbytes)` with zero dangling pointers."""
    if isinstance(buf, np.ndarray):
        arr = np.ascontiguousarray(buf)
        return arr, int(arr.ctypes.data), int(arr.nbytes)
    if isinstance(buf, (bytes, bytearray)):
        n = len(buf)
        if n == 0:
            return buf, 0, 0
        arr = np.frombuffer(buf, dtype=np.uint8)
        return arr, int(arr.ctypes.data), n
    if isinstance(buf, memoryview):
        n = buf.nbytes
        if n == 0:
            return buf, 0, 0
        if buf.c_contiguous:
            arr = np.frombuffer(buf, dtype=np.uint8)
            return arr, int(arr.ctypes.data), n
        raw = buf.tobytes()
        arr = np.frombuffer(raw, dtype=np.uint8)
        return (raw, arr), int(arr.ctypes.data), len(raw)
    raise TypeError(f"Unsupported buffer type {type(buf).__name__}")


def native_encrypt_records(
    key32: bytes | bytearray,
    aad_prefix: bytes,
    epoch: int,
    start_idx: int,
    plain_bytes: bytes | bytearray | memoryview,
    plain_rec_bytes: int,
    num_threads: int = 8,
) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_AEAD:
        return None
    if len(key32) != 32 or plain_rec_bytes <= 0:
        return None
    n_bytes = len(plain_bytes)
    if n_bytes == 0:
        return b""
    if n_bytes % plain_rec_bytes != 0:
        return None
    cnt = n_bytes // plain_rec_bytes
    disk_sz = plain_rec_bytes + 20
    out_arr = np.empty((cnt * disk_sz,), dtype=np.uint8)
    k_keep, k_ptr, _ = _ptr_from_bytes_or_buf(key32)
    a_keep, a_ptr, _ = _ptr_from_bytes_or_buf(aad_prefix)
    in_keep, in_ptr, _ = _ptr_from_bytes_or_buf(plain_bytes)
    rc = int(
        lib.hkv_aead_encrypt_records(
            k_ptr,
            a_ptr,
            len(aad_prefix),
            int(epoch),
            int(start_idx),
            cnt,
            int(plain_rec_bytes),
            in_ptr,
            int(out_arr.ctypes.data),
            int(num_threads),
        )
    )
    del k_keep, a_keep, in_keep
    if rc != 0:
        return None
    return out_arr.tobytes()


def native_decrypt_records(
    key32: bytes | bytearray,
    aad_prefix: bytes,
    max_epoch: int,
    floors: Sequence[tuple[int, int]],
    span_start_idx: int,
    enc_bytes: bytes | bytearray | memoryview,
    plain_rec_bytes: int,
    rel_indices: Optional[np.ndarray | Sequence[int]] = None,
    num_threads: int = 8,
) -> tuple[int, Optional[bytes], int]:
    """Returns `(rc, plain_bytes_or_None, failed_rec_id)`:
    `rc == 0` success; `rc == -2` epoch/rollback; `rc == -3` GCM tag fail; `rc == -4` bounds; `rc == -99` unavailable."""
    lib = _load_once()
    if lib is None or not _HAS_AEAD:
        return -99, None, 0
    if len(key32) != 32 or plain_rec_bytes <= 0:
        return -1, None, 0
    disk_sz = plain_rec_bytes + 20
    n_bytes = len(enc_bytes)
    if n_bytes % disk_sz != 0:
        return -1, None, 0
    span_cnt = n_bytes // disk_sz
    rel_arr: Optional[np.ndarray] = None
    if rel_indices is not None:
        rel_arr = np.ascontiguousarray(rel_indices, dtype=np.int32)
        out_cnt = int(rel_arr.size)
        if out_cnt == 0:
            return 0, b"", 0
    else:
        out_cnt = span_cnt
        if out_cnt == 0:
            return 0, b"", 0

    if floors:
        cuts_arr = np.ascontiguousarray([int(x[0]) for x in floors], dtype=np.int64)
        eps_arr = np.ascontiguousarray([int(x[1]) for x in floors], dtype=np.uint32)
        cuts_ptr = int(cuts_arr.ctypes.data)
        eps_ptr = int(eps_arr.ctypes.data)
        n_floors = len(floors)
    else:
        cuts_arr = eps_arr = None
        cuts_ptr = eps_ptr = 0
        n_floors = 0

    out_arr = np.empty((out_cnt * plain_rec_bytes,), dtype=np.uint8)
    k_keep, k_ptr, _ = _ptr_from_bytes_or_buf(key32)
    a_keep, a_ptr, _ = _ptr_from_bytes_or_buf(aad_prefix)
    in_keep, in_ptr, _ = _ptr_from_bytes_or_buf(enc_bytes)
    rel_ptr = int(rel_arr.ctypes.data) if rel_arr is not None else 0
    failed_id = ctypes.c_uint64(0)

    rc = int(
        lib.hkv_aead_decrypt_records(
            k_ptr,
            a_ptr,
            len(aad_prefix),
            int(max_epoch),
            cuts_ptr,
            eps_ptr,
            n_floors,
            int(span_start_idx),
            span_cnt,
            rel_ptr,
            out_cnt,
            int(plain_rec_bytes),
            in_ptr,
            int(out_arr.ctypes.data),
            int(num_threads),
            ctypes.byref(failed_id),
        )
    )
    del k_keep, a_keep, in_keep, cuts_arr, eps_arr, rel_arr
    if rc != 0:
        return rc, None, int(failed_id.value)
    return 0, out_arr.tobytes(), 0


def native_pread_parallel(fd: int, length: int, offset: int, num_threads: int = 16) -> Optional[bytes]:
    """Parallel C/POSIX pread() returning exact `length` bytes (or None if native unavailable)."""
    lib = _load_once()
    if lib is None or length <= 0:
        return None
    buf = np.empty((length,), dtype=np.uint8)
    rc = int(lib.hkv_pread_parallel(int(fd), int(buf.ctypes.data), int(length), int(offset), int(num_threads)))
    if rc != 0:
        raise OSError(-rc if rc < 0 else rc, f"hkv_pread_parallel failed on fd={fd} off={offset} len={length}")
    return buf.tobytes()


def native_pread_parallel_into(fd: int, out_u8: np.ndarray, offset: int, num_threads: int = 16) -> bool:
    """Zero-copy parallel C/POSIX pread() directly into a contiguous writeable uint8 NumPy array."""
    lib = _load_once()
    if lib is None:
        return False
    if not (out_u8.flags.c_contiguous and out_u8.flags.writeable):
        raise ValueError("native_pread_parallel_into requires a C-contiguous, writeable NumPy array.")
    n = int(out_u8.nbytes)
    if n == 0:
        return True
    rc = int(lib.hkv_pread_parallel(int(fd), int(out_u8.ctypes.data), n, int(offset), int(num_threads)))
    if rc != 0:
        raise OSError(-rc if rc < 0 else rc, f"hkv_pread_parallel failed on fd={fd} off={offset} len={n}")
    return True


def native_dcbox_score_mla(
    qc: np.ndarray,
    qpe: np.ndarray,
    raw_boxes: np.ndarray | bytes | memoryview,
    rec_stride: int,
    n_boxes: int,
    num_threads: Optional[int] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Zero-unpack SIMD Higham-certified MLA DC-Box scorer directly over raw packed bytes.

    By default, cap per-call worker fan-out at eight and the CPUs available to
    this process, including Linux affinity and visible cgroup-v2 CPU quota limits.
    """
    lib = _load_once()
    if lib is None or n_boxes <= 0:
        return None
    qc_c = np.ascontiguousarray(qc, dtype=np.float32)
    qpe_c = np.ascontiguousarray(qpe, dtype=np.float32)
    nq, d_c = int(qc_c.shape[0]), int(qc_c.shape[1])
    d_pe = int(qpe_c.shape[1])
    ub = np.empty((nq, n_boxes), dtype=np.float32)
    mid = np.empty((nq, n_boxes), dtype=np.float32)
    b_keep, b_ptr, b_len = _ptr_from_bytes_or_buf(raw_boxes)
    if b_len < int(n_boxes) * int(rec_stride):
        return None
    rc = int(
        lib.hkv_dcbox_score_mla(
            int(qc_c.ctypes.data),
            int(qpe_c.ctypes.data),
            nq,
            d_c,
            d_pe,
            b_ptr,
            int(rec_stride),
            int(n_boxes),
            int(ub.ctypes.data),
            int(mid.ctypes.data),
            _default_native_score_threads() if num_threads is None else int(num_threads),
        )
    )
    del b_keep
    if rc != 0:
        return None
    return ub, mid


def native_radix_available() -> bool:
    _load_once()
    return _LIB is not None and _HAS_RADIX


def native_radix_root_key(
    format_version: int,
    page_tokens: int,
    model_fp32: bytes,
    schema_hash32: bytes,
) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(model_fp32) != 32 or len(schema_hash32) != 32 or page_tokens <= 0:
        return None
    out = np.empty((32,), dtype=np.uint8)
    m_keep, m_ptr, _ = _ptr_from_bytes_or_buf(model_fp32)
    s_keep, s_ptr, _ = _ptr_from_bytes_or_buf(schema_hash32)
    rc = int(
        lib.hkv_radix_root_key(
            int(format_version),
            int(page_tokens),
            m_ptr,
            s_ptr,
            int(out.ctypes.data),
        )
    )
    del m_keep, s_keep
    if rc != 0:
        return None
    return out.tobytes()


def native_radix_chain_key(parent_key32: bytes, token_ids: Sequence[int] | np.ndarray) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(parent_key32) != 32:
        return None
    tids = np.ascontiguousarray(token_ids, dtype=np.uint32)
    if tids.ndim != 1 or tids.size == 0:
        return None
    out = np.empty((32,), dtype=np.uint8)
    p_keep, p_ptr, _ = _ptr_from_bytes_or_buf(parent_key32)
    rc = int(
        lib.hkv_radix_chain_key(
            p_ptr,
            int(tids.ctypes.data),
            int(tids.size),
            int(out.ctypes.data),
        )
    )
    del p_keep, tids
    if rc != 0:
        return None
    return out.tobytes()


def native_radix_chain_pages(
    root_key32: bytes,
    token_ids: Sequence[int] | np.ndarray,
    page_tokens: int,
) -> Optional[list[bytes]]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(root_key32) != 32 or page_tokens <= 0:
        return None
    tids = np.ascontiguousarray(token_ids, dtype=np.uint32)
    if tids.ndim != 1:
        return None
    if tids.size == 0:
        return []
    n_pages = (int(tids.size) + int(page_tokens) - 1) // int(page_tokens)
    out = np.empty((n_pages, 32), dtype=np.uint8)
    r_keep, r_ptr, _ = _ptr_from_bytes_or_buf(root_key32)
    got = int(
        lib.hkv_radix_chain_pages(
            r_ptr,
            int(tids.ctypes.data),
            int(tids.size),
            int(page_tokens),
            int(out.ctypes.data),
            n_pages,
        )
    )
    del r_keep, tids
    if got != n_pages:
        return None
    return [out[i].tobytes() for i in range(n_pages)]


def native_radix_encode_header(
    *,
    format_version: int,
    page_tokens: int,
    n_tokens: int,
    flags: int,
    depth_pages: int,
    prefix_tokens: int,
    kv_bytes: int,
    index_bytes: int,
    recurrent_bytes: int,
    node_key32: bytes,
    parent_key32: bytes,
    payload: bytes | bytearray | memoryview,
) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(node_key32) != 32 or len(parent_key32) != 32:
        return None
    hdr = np.empty((160,), dtype=np.uint8)
    nk_keep, nk_ptr, _ = _ptr_from_bytes_or_buf(node_key32)
    pk_keep, pk_ptr, _ = _ptr_from_bytes_or_buf(parent_key32)
    p_keep, p_ptr, p_len = _ptr_from_bytes_or_buf(payload)
    rc = int(
        lib.hkv_radix_encode_header(
            int(hdr.ctypes.data),
            int(format_version),
            int(page_tokens),
            int(n_tokens),
            int(flags),
            int(depth_pages),
            int(prefix_tokens),
            int(kv_bytes),
            int(index_bytes),
            int(recurrent_bytes),
            nk_ptr,
            pk_ptr,
            p_ptr,
            p_len,
        )
    )
    del nk_keep, pk_keep, p_keep
    if rc != 0:
        return None
    return hdr.tobytes()


def native_radix_verify_record(
    record: bytes | bytearray | memoryview,
    expected_node_key32: Optional[bytes] = None,
) -> Optional[tuple[int, dict[str, Any]]]:
    """Return `(rc, header_dict)` or `None` if native radix ABI is unavailable."""
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    r_keep, r_ptr, r_len = _ptr_from_bytes_or_buf(record)
    if expected_node_key32 is not None:
        if len(expected_node_key32) != 32:
            return -6, {}
        ek_keep, ek_ptr, _ = _ptr_from_bytes_or_buf(expected_node_key32)
    else:
        ek_keep, ek_ptr = None, 0

    pt = ctypes.c_uint32(0)
    nt = ctypes.c_uint32(0)
    fl = ctypes.c_uint32(0)
    dp = ctypes.c_uint32(0)
    px = ctypes.c_uint64(0)
    kb = ctypes.c_uint64(0)
    ib = ctypes.c_uint64(0)
    rb = ctypes.c_uint64(0)
    out_nk = np.empty((32,), dtype=np.uint8)
    out_pk = np.empty((32,), dtype=np.uint8)
    rc = int(
        lib.hkv_radix_verify_record(
            r_ptr,
            r_len,
            ek_ptr,
            ctypes.byref(pt),
            ctypes.byref(nt),
            ctypes.byref(fl),
            ctypes.byref(dp),
            ctypes.byref(px),
            ctypes.byref(kb),
            ctypes.byref(ib),
            ctypes.byref(rb),
            int(out_nk.ctypes.data),
            int(out_pk.ctypes.data),
        )
    )
    del r_keep, ek_keep
    if rc != 0:
        return rc, {}
    return 0, {
        "page_tokens": int(pt.value),
        "n_tokens": int(nt.value),
        "flags": int(fl.value),
        "depth_pages": int(dp.value),
        "prefix_tokens": int(px.value),
        "kv_bytes": int(kb.value),
        "index_bytes": int(ib.value),
        "recurrent_bytes": int(rb.value),
        "node_key": out_nk.tobytes(),
        "parent_key": out_pk.tobytes(),
    }


def native_radix_score_xq_bounds(
    q_f: np.ndarray,
    raw_xq: np.ndarray | bytes | memoryview,
    di: int,
    n_keys: int,
    inv_sq: float,
    rec_stride: Optional[int] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Zero-unpack Zig SIMD certified `[lo, hi]` screening over packed `Di + 4` byte `.xq` slices."""
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if n_keys <= 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    stride = int(di + 4) if rec_stride is None else int(rec_stride)
    qf_c = np.ascontiguousarray(q_f, dtype=np.float32)
    if qf_c.ndim != 2 or int(qf_c.shape[1]) != int(di):
        return None
    h_idx = int(qf_c.shape[0])
    lo = np.empty((n_keys,), dtype=np.float64)
    hi = np.empty((n_keys,), dtype=np.float64)
    x_keep, x_ptr, x_len = _ptr_from_bytes_or_buf(raw_xq)
    if x_len < int(n_keys) * stride:
        return None
    rc = int(
        lib.hkv_radix_score_xq_bounds(
            int(qf_c.ctypes.data),
            h_idx,
            int(di),
            x_ptr,
            stride,
            int(n_keys),
            float(inv_sq),
            int(lo.ctypes.data),
            int(hi.ctypes.data),
        )
    )
    del x_keep, qf_c
    if rc != 0:
        return None
    return lo, hi


def native_wht_available() -> bool:
    _load_once()
    return _LIB is not None and _HAS_WHT


def native_eps_available() -> bool:
    _load_once()
    return _LIB is not None and _HAS_EPS


def native_wht_rht(arr_f32: np.ndarray, seed: int, *, inverse: bool = False) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    out = np.array(arr_f32, dtype=np.float32, copy=True, order="C")
    if out.ndim == 1:
        n_rows, dim = 1, int(out.shape[0])
    elif out.ndim == 2:
        n_rows, dim = int(out.shape[0]), int(out.shape[1])
    else:
        return None
    fn = lib.hkv_wht_rht_inverse if inverse else lib.hkv_wht_rht_forward
    rc = int(fn(int(out.ctypes.data), n_rows, dim, int(seed) & 0xFFFFFFFFFFFFFFFF))
    if rc != 0:
        return None
    return out


def native_wht_quantize_batch(
    in_f32: np.ndarray,
    bits: int,
    seed: int,
    *,
    with_qjl: bool = False,
    qjl_seed: int = 0,
) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    arr = np.ascontiguousarray(in_f32, dtype=np.float32)
    if arr.ndim != 2:
        return None
    n_rows, dim = int(arr.shape[0]), int(arr.shape[1])
    if n_rows == 0:
        return b""
    payload_b = (dim * int(bits) + 7) // 8
    rec_stride = 2 + payload_b + ((2 + dim // 8) if with_qjl else 0)
    out = np.empty((n_rows * rec_stride,), dtype=np.uint8)
    rc = int(
        lib.hkv_wht_quantize_batch(
            int(arr.ctypes.data),
            n_rows,
            dim,
            int(bits),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            1 if with_qjl else 0,
            int(qjl_seed) & 0xFFFFFFFFFFFFFFFF,
            int(out.ctypes.data),
            int(out.nbytes),
        )
    )
    if rc != 0:
        return None
    return out.tobytes()


def native_wht_dequantize_batch(
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    n_rows: int,
    dim: int,
    bits: int,
    seed: int,
    *,
    with_qjl: bool = False,
    invert_rht: bool = True,
) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    if n_rows == 0:
        return np.empty((0, int(dim)), dtype=np.float32)
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_bytes)
    out = np.empty((int(n_rows), int(dim)), dtype=np.float32)
    rc = int(
        lib.hkv_wht_dequantize_batch(
            ptr,
            nlen,
            int(n_rows),
            int(dim),
            int(bits),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            1 if with_qjl else 0,
            1 if invert_rht else 0,
            int(out.ctypes.data),
        )
    )
    del keep
    if rc != 0:
        return None
    return out


def native_wht_score_keys(
    q_in: np.ndarray,
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    n_keys: int,
    bits: int,
    seed: int,
    *,
    with_qjl: bool = False,
    qjl_seed: int = 0,
) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    q_c = np.ascontiguousarray(q_in, dtype=np.float32)
    if q_c.ndim != 2:
        return None
    n_q, dim = int(q_c.shape[0]), int(q_c.shape[1])
    if n_q == 0 or n_keys == 0:
        return np.empty((n_q, int(n_keys)), dtype=np.float32)
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_bytes)
    out = np.empty((n_q, int(n_keys)), dtype=np.float32)
    rc = int(
        lib.hkv_wht_score_keys(
            int(q_c.ctypes.data),
            n_q,
            dim,
            ptr,
            nlen,
            int(n_keys),
            int(bits),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            1 if with_qjl else 0,
            int(qjl_seed) & 0xFFFFFFFFFFFFFFFF,
            int(out.ctypes.data),
        )
    )
    del keep, q_c
    if rc != 0:
        return None
    return out


def native_eps_score_moment_boxes(
    q: np.ndarray,
    raw_boxes: bytes | bytearray | memoryview | np.ndarray,
    rec_stride: int,
    n_blocks: int,
    attn_scale: float,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lib = _load_once()
    if lib is None or not _HAS_EPS:
        return None
    if n_blocks <= 0:
        e = np.empty((0,), dtype=np.float64)
        return e, e.copy(), e.copy()
    q_c = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
    dim = int(q_c.size)
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_boxes)
    if nlen < int(n_blocks) * int(rec_stride):
        return None
    ub = np.empty((int(n_blocks),), dtype=np.float64)
    lb = np.empty((int(n_blocks),), dtype=np.float64)
    rv = np.empty((int(n_blocks),), dtype=np.float64)
    rc = int(
        lib.hkv_eps_score_moment_boxes(
            int(q_c.ctypes.data),
            dim,
            ptr,
            int(rec_stride),
            int(n_blocks),
            float(attn_scale),
            int(ub.ctypes.data),
            int(lb.ctypes.data),
            int(rv.ctypes.data),
        )
    )
    del keep, q_c
    if rc != 0:
        return None
    return ub, lb, rv


def native_eps_accumulate_value_residual(
    raw_boxes: bytes | bytearray | memoryview | np.ndarray,
    rec_stride: int,
    dim: int,
    pruned_ids: np.ndarray,
    w_tilde: np.ndarray,
) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_EPS:
        return None
    pids = np.ascontiguousarray(pruned_ids, dtype=np.int32).reshape(-1)
    wt = np.ascontiguousarray(w_tilde, dtype=np.float64).reshape(-1)
    if pids.size == 0:
        return np.zeros((int(dim),), dtype=np.float64)
    if pids.size != wt.size:
        return None
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_boxes)
    out = np.zeros((int(dim),), dtype=np.float64)
    rc = int(
        lib.hkv_eps_accumulate_value_residual(
            ptr,
            nlen,
            int(rec_stride),
            int(dim),
            int(pids.ctypes.data),
            int(wt.ctypes.data),
            int(pids.size),
            int(out.ctypes.data),
        )
    )
    del keep, pids, wt
    if rc != 0:
        return None
    return out


def native_sbox_score_qwen4(
    q_f: np.ndarray,
    raw_sboxes: np.ndarray | bytes | memoryview,
    rec_stride: int,
    n_sboxes: int,
    inv_sq: float,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Zero-unpack SIMD Higham-certified Qwen4 Super-Box scorer directly over raw .sbox bytes."""
    lib = _load_once()
    if lib is None or n_sboxes <= 0:
        return None
    qf_c = np.ascontiguousarray(q_f, dtype=np.float32)
    H_idx, Di = int(qf_c.shape[0]), int(qf_c.shape[1])
    ub = np.empty((n_sboxes,), dtype=np.float32)
    mid = np.empty((n_sboxes,), dtype=np.float32)
    b_keep, b_ptr, b_len = _ptr_from_bytes_or_buf(raw_sboxes)
    if b_len < int(n_sboxes) * int(rec_stride):
        return None
    rc = int(
        lib.hkv_sbox_score_qwen4(
            int(qf_c.ctypes.data),
            H_idx,
            Di,
            b_ptr,
            int(rec_stride),
            int(n_sboxes),
            float(inv_sq),
            int(ub.ctypes.data),
            int(mid.ctypes.data),
        )
    )
    del b_keep
    if rc != 0:
        return None
    return ub, mid


def native_radix_available() -> bool:
    _load_once()
    return _LIB is not None and _HAS_RADIX


def native_radix_root_key(
    format_version: int,
    page_tokens: int,
    model_fp32: bytes,
    schema_hash32: bytes,
) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(model_fp32) != 32 or len(schema_hash32) != 32 or page_tokens <= 0:
        return None
    out = np.empty((32,), dtype=np.uint8)
    m_keep, m_ptr, _ = _ptr_from_bytes_or_buf(model_fp32)
    s_keep, s_ptr, _ = _ptr_from_bytes_or_buf(schema_hash32)
    rc = int(
        lib.hkv_radix_root_key(
            int(format_version),
            int(page_tokens),
            m_ptr,
            s_ptr,
            int(out.ctypes.data),
        )
    )
    del m_keep, s_keep
    if rc != 0:
        return None
    return out.tobytes()


def native_radix_chain_key(parent_key32: bytes, token_ids: Sequence[int] | np.ndarray) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(parent_key32) != 32:
        return None
    tids = np.ascontiguousarray(token_ids, dtype=np.uint32)
    if tids.ndim != 1 or tids.size == 0:
        return None
    out = np.empty((32,), dtype=np.uint8)
    p_keep, p_ptr, _ = _ptr_from_bytes_or_buf(parent_key32)
    rc = int(
        lib.hkv_radix_chain_key(
            p_ptr,
            int(tids.ctypes.data),
            int(tids.size),
            int(out.ctypes.data),
        )
    )
    del p_keep, tids
    if rc != 0:
        return None
    return out.tobytes()


def native_radix_chain_pages(
    root_key32: bytes,
    token_ids: Sequence[int] | np.ndarray,
    page_tokens: int,
) -> Optional[list[bytes]]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(root_key32) != 32 or page_tokens <= 0:
        return None
    tids = np.ascontiguousarray(token_ids, dtype=np.uint32)
    if tids.ndim != 1:
        return None
    if tids.size == 0:
        return []
    n_pages = (int(tids.size) + int(page_tokens) - 1) // int(page_tokens)
    out = np.empty((n_pages, 32), dtype=np.uint8)
    r_keep, r_ptr, _ = _ptr_from_bytes_or_buf(root_key32)
    got = int(
        lib.hkv_radix_chain_pages(
            r_ptr,
            int(tids.ctypes.data),
            int(tids.size),
            int(page_tokens),
            int(out.ctypes.data),
            n_pages,
        )
    )
    del r_keep, tids
    if got != n_pages:
        return None
    return [out[i].tobytes() for i in range(n_pages)]


def native_radix_encode_header(
    *,
    format_version: int,
    page_tokens: int,
    n_tokens: int,
    flags: int,
    depth_pages: int,
    prefix_tokens: int,
    kv_bytes: int,
    index_bytes: int,
    recurrent_bytes: int,
    node_key32: bytes,
    parent_key32: bytes,
    payload: bytes | bytearray | memoryview,
) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if len(node_key32) != 32 or len(parent_key32) != 32:
        return None
    hdr = np.empty((160,), dtype=np.uint8)
    nk_keep, nk_ptr, _ = _ptr_from_bytes_or_buf(node_key32)
    pk_keep, pk_ptr, _ = _ptr_from_bytes_or_buf(parent_key32)
    p_keep, p_ptr, p_len = _ptr_from_bytes_or_buf(payload)
    rc = int(
        lib.hkv_radix_encode_header(
            int(hdr.ctypes.data),
            int(format_version),
            int(page_tokens),
            int(n_tokens),
            int(flags),
            int(depth_pages),
            int(prefix_tokens),
            int(kv_bytes),
            int(index_bytes),
            int(recurrent_bytes),
            nk_ptr,
            pk_ptr,
            p_ptr,
            p_len,
        )
    )
    del nk_keep, pk_keep, p_keep
    if rc != 0:
        return None
    return hdr.tobytes()


def native_radix_verify_record(
    record: bytes | bytearray | memoryview,
    expected_node_key32: Optional[bytes] = None,
) -> Optional[tuple[int, dict[str, Any]]]:
    """Return `(rc, header_dict)` or `None` if native radix ABI is unavailable."""
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    r_keep, r_ptr, r_len = _ptr_from_bytes_or_buf(record)
    if expected_node_key32 is not None:
        if len(expected_node_key32) != 32:
            return -6, {}
        ek_keep, ek_ptr, _ = _ptr_from_bytes_or_buf(expected_node_key32)
    else:
        ek_keep, ek_ptr = None, 0

    pt = ctypes.c_uint32(0)
    nt = ctypes.c_uint32(0)
    fl = ctypes.c_uint32(0)
    dp = ctypes.c_uint32(0)
    px = ctypes.c_uint64(0)
    kb = ctypes.c_uint64(0)
    ib = ctypes.c_uint64(0)
    rb = ctypes.c_uint64(0)
    out_nk = np.empty((32,), dtype=np.uint8)
    out_pk = np.empty((32,), dtype=np.uint8)
    rc = int(
        lib.hkv_radix_verify_record(
            r_ptr,
            r_len,
            ek_ptr,
            ctypes.byref(pt),
            ctypes.byref(nt),
            ctypes.byref(fl),
            ctypes.byref(dp),
            ctypes.byref(px),
            ctypes.byref(kb),
            ctypes.byref(ib),
            ctypes.byref(rb),
            int(out_nk.ctypes.data),
            int(out_pk.ctypes.data),
        )
    )
    del r_keep, ek_keep
    if rc != 0:
        return rc, {}
    return 0, {
        "page_tokens": int(pt.value),
        "n_tokens": int(nt.value),
        "flags": int(fl.value),
        "depth_pages": int(dp.value),
        "prefix_tokens": int(px.value),
        "kv_bytes": int(kb.value),
        "index_bytes": int(ib.value),
        "recurrent_bytes": int(rb.value),
        "node_key": out_nk.tobytes(),
        "parent_key": out_pk.tobytes(),
    }


def native_radix_score_xq_bounds(
    q_f: np.ndarray,
    raw_xq: np.ndarray | bytes | memoryview,
    di: int,
    n_keys: int,
    inv_sq: float,
    rec_stride: Optional[int] = None,
) -> Optional[tuple[np.ndarray, np.ndarray]]:
    """Zero-unpack Zig SIMD certified `[lo, hi]` screening over packed `Di + 4` byte `.xq` slices."""
    lib = _load_once()
    if lib is None or not _HAS_RADIX:
        return None
    if n_keys <= 0:
        return np.empty((0,), dtype=np.float64), np.empty((0,), dtype=np.float64)
    stride = int(di + 4) if rec_stride is None else int(rec_stride)
    qf_c = np.ascontiguousarray(q_f, dtype=np.float32)
    if qf_c.ndim != 2 or int(qf_c.shape[1]) != int(di):
        return None
    h_idx = int(qf_c.shape[0])
    lo = np.empty((n_keys,), dtype=np.float64)
    hi = np.empty((n_keys,), dtype=np.float64)
    x_keep, x_ptr, x_len = _ptr_from_bytes_or_buf(raw_xq)
    if x_len < int(n_keys) * stride:
        return None
    rc = int(
        lib.hkv_radix_score_xq_bounds(
            int(qf_c.ctypes.data),
            h_idx,
            int(di),
            x_ptr,
            stride,
            int(n_keys),
            float(inv_sq),
            int(lo.ctypes.data),
            int(hi.ctypes.data),
        )
    )
    del x_keep, qf_c
    if rc != 0:
        return None
    return lo, hi


def native_wht_available() -> bool:
    _load_once()
    return _LIB is not None and _HAS_WHT


def native_eps_available() -> bool:
    _load_once()
    return _LIB is not None and _HAS_EPS


def native_wht_rht(arr_f32: np.ndarray, seed: int, *, inverse: bool = False) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    out = np.array(arr_f32, dtype=np.float32, copy=True, order="C")
    if out.ndim == 1:
        n_rows, dim = 1, int(out.shape[0])
    elif out.ndim == 2:
        n_rows, dim = int(out.shape[0]), int(out.shape[1])
    else:
        return None
    fn = lib.hkv_wht_rht_inverse if inverse else lib.hkv_wht_rht_forward
    rc = int(fn(int(out.ctypes.data), n_rows, dim, int(seed) & 0xFFFFFFFFFFFFFFFF))
    if rc != 0:
        return None
    return out


def native_wht_quantize_batch(
    in_f32: np.ndarray,
    bits: int,
    seed: int,
    *,
    with_qjl: bool = False,
    qjl_seed: int = 0,
) -> Optional[bytes]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    arr = np.ascontiguousarray(in_f32, dtype=np.float32)
    if arr.ndim != 2:
        return None
    n_rows, dim = int(arr.shape[0]), int(arr.shape[1])
    if n_rows == 0:
        return b""
    payload_b = (dim * int(bits) + 7) // 8
    rec_stride = 2 + payload_b + ((2 + dim // 8) if with_qjl else 0)
    out = np.empty((n_rows * rec_stride,), dtype=np.uint8)
    rc = int(
        lib.hkv_wht_quantize_batch(
            int(arr.ctypes.data),
            n_rows,
            dim,
            int(bits),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            1 if with_qjl else 0,
            int(qjl_seed) & 0xFFFFFFFFFFFFFFFF,
            int(out.ctypes.data),
            int(out.nbytes),
        )
    )
    if rc != 0:
        return None
    return out.tobytes()


def native_wht_dequantize_batch(
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    n_rows: int,
    dim: int,
    bits: int,
    seed: int,
    *,
    with_qjl: bool = False,
    invert_rht: bool = True,
) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    if n_rows == 0:
        return np.empty((0, int(dim)), dtype=np.float32)
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_bytes)
    out = np.empty((int(n_rows), int(dim)), dtype=np.float32)
    rc = int(
        lib.hkv_wht_dequantize_batch(
            ptr,
            nlen,
            int(n_rows),
            int(dim),
            int(bits),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            1 if with_qjl else 0,
            1 if invert_rht else 0,
            int(out.ctypes.data),
        )
    )
    del keep
    if rc != 0:
        return None
    return out


def native_wht_score_keys(
    q_in: np.ndarray,
    raw_bytes: bytes | bytearray | memoryview | np.ndarray,
    n_keys: int,
    bits: int,
    seed: int,
    *,
    with_qjl: bool = False,
    qjl_seed: int = 0,
) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_WHT:
        return None
    q_c = np.ascontiguousarray(q_in, dtype=np.float32)
    if q_c.ndim != 2:
        return None
    n_q, dim = int(q_c.shape[0]), int(q_c.shape[1])
    if n_q == 0 or n_keys == 0:
        return np.empty((n_q, int(n_keys)), dtype=np.float32)
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_bytes)
    out = np.empty((n_q, int(n_keys)), dtype=np.float32)
    rc = int(
        lib.hkv_wht_score_keys(
            int(q_c.ctypes.data),
            n_q,
            dim,
            ptr,
            nlen,
            int(n_keys),
            int(bits),
            int(seed) & 0xFFFFFFFFFFFFFFFF,
            1 if with_qjl else 0,
            int(qjl_seed) & 0xFFFFFFFFFFFFFFFF,
            int(out.ctypes.data),
        )
    )
    del keep, q_c
    if rc != 0:
        return None
    return out


def native_eps_score_moment_boxes(
    q: np.ndarray,
    raw_boxes: bytes | bytearray | memoryview | np.ndarray,
    rec_stride: int,
    n_blocks: int,
    attn_scale: float,
) -> Optional[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    lib = _load_once()
    if lib is None or not _HAS_EPS:
        return None
    if n_blocks <= 0:
        e = np.empty((0,), dtype=np.float64)
        return e, e.copy(), e.copy()
    q_c = np.ascontiguousarray(q, dtype=np.float32).reshape(-1)
    dim = int(q_c.size)
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_boxes)
    if nlen < int(n_blocks) * int(rec_stride):
        return None
    ub = np.empty((int(n_blocks),), dtype=np.float64)
    lb = np.empty((int(n_blocks),), dtype=np.float64)
    rv = np.empty((int(n_blocks),), dtype=np.float64)
    rc = int(
        lib.hkv_eps_score_moment_boxes(
            int(q_c.ctypes.data),
            dim,
            ptr,
            int(rec_stride),
            int(n_blocks),
            float(attn_scale),
            int(ub.ctypes.data),
            int(lb.ctypes.data),
            int(rv.ctypes.data),
        )
    )
    del keep, q_c
    if rc != 0:
        return None
    return ub, lb, rv


def native_eps_accumulate_value_residual(
    raw_boxes: bytes | bytearray | memoryview | np.ndarray,
    rec_stride: int,
    dim: int,
    pruned_ids: np.ndarray,
    w_tilde: np.ndarray,
) -> Optional[np.ndarray]:
    lib = _load_once()
    if lib is None or not _HAS_EPS:
        return None
    pids = np.ascontiguousarray(pruned_ids, dtype=np.int32).reshape(-1)
    wt = np.ascontiguousarray(w_tilde, dtype=np.float64).reshape(-1)
    if pids.size == 0:
        return np.zeros((int(dim),), dtype=np.float64)
    if pids.size != wt.size:
        return None
    keep, ptr, nlen = _ptr_from_bytes_or_buf(raw_boxes)
    out = np.zeros((int(dim),), dtype=np.float64)
    rc = int(
        lib.hkv_eps_accumulate_value_residual(
            ptr,
            nlen,
            int(rec_stride),
            int(dim),
            int(pids.ctypes.data),
            int(wt.ctypes.data),
            int(pids.size),
            int(out.ctypes.data),
        )
    )
    del keep, pids, wt
    if rc != 0:
        return None
    return out
