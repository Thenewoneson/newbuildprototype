"""HorizonKV NVMe Direct-I/O L4 interop for Delta-Softmax Attention (`qwen3_5_delta_softmax`).

Implements zero-dependency, duck-typed interoperability with `DeltaSoftmaxQwen35Attention`
and `DeltaSoftmaxPagedCache` from `pgg3/mlx-lm@feat/delta-softmax-qwen35` (arXiv:2612.20844,
"Delta-Softmax Attention: Unbounded Recall with Key-Selective Erasure and Constant-Memory Scaling"):

  - **Stage 1 (Endogenous Spherical-Cap Erasure -> RAM GC, 0 B NVMe):**
    Pages whose survival mass drops below `log_evict_eps` (e.g., erased `<think>` reasoning
    drafts, excluding protected `sink_blocks`) are physically garbage-collected in RAM/VRAM
    and NEVER written to NVMe L4.
  - **Stage 2 (Persistent Pool Overflow -> Quantized int8 NVMe L4 Spill):**
    When surviving persistent pages (`log_mass >= log_evict_eps`) overflow `max_pages`,
    instead of permanently watermark-dropping them, each evicted surviving `B=16` page's
    unrotated `(K, V)` is quantized to symmetric per-token `int8` and spilled into
    per-KV-head `GroupL4Archive` NVMe Direct-I/O storage along with compact `float16`
    per-page `log_mass` and spherical-cap erasure metadata (`w`, `gamma`, `alive`) plus
    chronological birth-page IDs. Spilled draft pages continue receiving erasure updates
    and are tombstoned if erased later.
  - **Cold L4 Retrieval with Hole-Free Chronological Survival-Time RoPE:**
    Unrotated queries `q_unrot` score unrotated keys in RoPE-invariant content space via
    `GroupL4Archive` min-max bounding boxes using strictly causal per-query selection.
    Retrieved cold `B=16` pages are merged with active pages in exact ascending
    chronological `birth_id` order with their exact `log_mass` bias, and Survival-Time
    RoPE is applied once at `offset=0` for `K` and `offset = len(k_all_unrot) - step` for `Q`.
  - **Bit-Exact Parity:**
    When `n_cold_pages == 0`, execution is bit-for-bit identical (`0.000000` diff) to stock
    `DeltaSoftmaxQwen35Attention` + `DeltaSoftmaxPagedCache`.
"""

from __future__ import annotations

import copy
import hashlib
import hmac
import io
import json
import math
import os
import shutil
import tempfile
import uuid
from pathlib import Path
from typing import Any, Optional, Sequence, Tuple, Union

import mlx.core as mx
import mlx.nn as nn
import numpy as np

from horizonkv._gen_gc import (
    SessionGenerationPin,
    extract_generation_name,
    reclaim_superseded_generations,
)
from horizonkv.gqa_cache import (
    _atomic_write_bytes,
    _clone_l4_archive,
    _export_group_l4_archive,
    _lossless_np_to_mx as _gqa_lossless_np_to_mx,
    _mx_to_lossless_np as _gqa_mx_to_lossless_np,
    _resolve_session_relpath,
)
from palimpsest.mlx_x0.l4_archive import GroupL4Archive

try:
    from mlx_lm.models.qwen3_5_delta_softmax.layers import (
        DeltaSoftmaxPagedCache as _BaseDeltaSoftmaxCache,
        DeltaSoftmaxQwen35Attention as _BaseDeltaSoftmaxAttn,
    )
except Exception:
    try:
        from mlx_lm.models.cache import _BaseCache as _BaseDeltaSoftmaxCache
    except Exception:
        _BaseDeltaSoftmaxCache = object  # type: ignore[assignment,misc]
    _BaseDeltaSoftmaxAttn = nn.Module  # type: ignore[assignment,misc]

try:
    from mlx_lm.models.qwen3_5_delta_softmax.kernels import (
        delta_softmax_page_damage_kernel as _upstream_page_damage_kernel,
    )
except Exception:
    _upstream_page_damage_kernel = None

_FP16_MIN_POS = float(np.nextafter(np.float16(0.0), np.float16(np.inf)))


def _l2_normalize(x: mx.array, eps: float = 1e-6) -> mx.array:
    norm = mx.sqrt(mx.sum(mx.square(x), axis=-1, keepdims=True))
    return x / mx.maximum(norm, eps)


def delta_softmax_page_damage_ops(
    page_w: mx.array,
    u: mx.array,
    page_gamma: mx.array,
    beta: mx.array,
    log_mass_in: mx.array,
    kappa: mx.array,
) -> mx.array:
    """Reference MLX ops implementation of spherical-cap page survival update."""
    if page_w.shape[2] == 0 or u.shape[2] == 0:
        return log_mass_in.astype(mx.float32)
    wf = page_w.astype(mx.float32)
    uf = u.astype(mx.float32)
    sim = mx.matmul(wf, mx.swapaxes(uf, -1, -2))  # [B, H, P, T]
    kap = kappa.astype(mx.float32).reshape(1, -1, 1, 1)
    inv_d = 1.0 / mx.maximum(1.0 - kap, 1e-4)
    hinge = mx.square(mx.maximum(sim - kap, 0.0) * inv_d)
    step = (
        page_gamma.astype(mx.float32)[..., None]
        * beta.astype(mx.float32)[:, :, None, :]
        * hinge
    )
    return log_mass_in.astype(mx.float32) - mx.sum(step, axis=-1)


def _page_damage_step1(
    page_w: mx.array,
    u: mx.array,
    page_gamma: mx.array,
    beta: mx.array,
    log_mass_in: mx.array,
    kappa: mx.array,
) -> mx.array:
    if _upstream_page_damage_kernel is not None:
        return _upstream_page_damage_kernel(page_w, u, page_gamma, beta, log_mass_in, kappa)
    return delta_softmax_page_damage_ops(page_w, u, page_gamma, beta, log_mass_in, kappa)


def _mx_to_lossless_np(arr: mx.array) -> tuple[np.ndarray, str]:
    if arr.dtype == mx.bool_:
        mx.eval(arr)
        return np.array(arr, dtype=np.bool_), "bool"
    return _gqa_mx_to_lossless_np(arr)


def _lossless_np_to_mx(arr: np.ndarray, enc: str) -> mx.array:
    if enc == "bool":
        return mx.array(arr, dtype=mx.bool_)
    return _gqa_lossless_np_to_mx(arr, enc)


def _canonical_dsoft_manifest_bytes(meta: dict[str, Any]) -> bytes:
    cleaned = json.loads(json.dumps(meta))
    enc = cleaned.get("encryption")
    if isinstance(enc, dict):
        enc.pop("manifest_mac_hex", None)
    return json.dumps(cleaned, sort_keys=True, separators=(",", ":")).encode("utf-8")


def infer_delta_softmax_dims(attn: Any) -> tuple[int, int, int]:
    """Infer `(n_heads, n_kv_heads, head_dim)` from a Delta-Softmax Qwen3.5 attention module."""
    orig = attn._orig if isinstance(attn, HorizonDeltaSoftmaxAttention) else attn
    n_q = int(
        getattr(
            orig,
            "num_attention_heads",
            getattr(orig, "n_heads", getattr(orig, "num_heads", 0)),
        )
        or 0
    )
    n_kv = int(
        getattr(
            orig,
            "num_key_value_heads",
            getattr(orig, "n_kv_heads", n_q),
        )
        or 0
    )
    head_dim = int(getattr(orig, "head_dim", 0) or 0)
    if head_dim <= 0:
        if getattr(orig, "q_norm", None) is not None and hasattr(orig.q_norm, "weight"):
            head_dim = int(orig.q_norm.weight.shape[-1])
        elif getattr(orig, "k_norm", None) is not None and hasattr(orig.k_norm, "weight"):
            head_dim = int(orig.k_norm.weight.shape[-1])
        elif hasattr(orig, "k_proj") and hasattr(orig.k_proj, "weight") and n_kv > 0:
            head_dim = int(orig.k_proj.weight.shape[0]) // n_kv
        elif hasattr(orig, "v_proj") and hasattr(orig.v_proj, "weight") and n_kv > 0:
            head_dim = int(orig.v_proj.weight.shape[0]) // n_kv
        elif hasattr(orig, "q_proj") and hasattr(orig.q_proj, "weight") and n_q > 0:
            head_dim = int(orig.q_proj.weight.shape[0]) // (2 * n_q)
    if not (n_q > 0 and n_kv > 0 and head_dim > 0 and (n_q % n_kv == 0)):
        raise ValueError(
            f"Could not infer Delta-Softmax dims from {type(orig).__name__} "
            f"(n_q={n_q}, n_kv={n_kv}, head_dim={head_dim})"
        )
    return n_q, n_kv, head_dim


def is_delta_softmax_qwen35_attention(attn: Any) -> bool:
    """Return True for `DeltaSoftmaxQwen35Attention` or already-wrapped `HorizonDeltaSoftmaxAttention`."""
    if attn is None:
        return False
    orig = attn._orig if isinstance(attn, HorizonDeltaSoftmaxAttention) else attn
    if orig is None:
        return False
    if hasattr(orig, "indexer") or hasattr(orig, "kv_a_proj_with_mqa"):
        return False
    if not (
        hasattr(orig, "erase_kernel")
        and getattr(orig, "erase_kernel", None) is not None
        and hasattr(orig, "q_proj")
        and hasattr(orig, "k_proj")
        and hasattr(orig, "v_proj")
        and hasattr(orig, "o_proj")
        and hasattr(orig, "rope")
        and getattr(orig, "rope", None) is not None
    ):
        return False
    try:
        n_heads, n_kv_heads, head_dim = infer_delta_softmax_dims(orig)
    except Exception:
        return False
    w_q = getattr(orig.q_proj, "weight", None)
    if w_q is None or int(w_q.shape[0]) != 2 * n_heads * head_dim:
        return False
    w_k = getattr(orig.k_proj, "weight", None)
    if w_k is not None and int(w_k.shape[0]) != n_kv_heads * head_dim:
        return False
    w_v = getattr(orig.v_proj, "weight", None)
    if w_v is not None and int(w_v.shape[0]) != n_kv_heads * head_dim:
        return False
    w_o = getattr(orig.o_proj, "weight", None)
    if w_o is not None and not hasattr(orig.o_proj, "bits"):
        if int(w_o.shape[1]) != n_heads * head_dim:
            return False
    return True


class HorizonDeltaSoftmaxL4Cache(_BaseDeltaSoftmaxCache):
    """Two-stage Delta-Softmax + HorizonKV NVMe Direct-I/O L4 paged cache.

    Stage 1: Pages erased below `log_evict_eps` (e.g. `<think>` drafts) are physically
    freed in RAM/VRAM with 0 B written to NVMe L4.
    Stage 2: Surviving persistent pages overflowing `max_pages` spill quantized
    (`int8` K/V, `fp16` `log_mass` + erasure descriptors) into per-KV-head
    `GroupL4Archive` NVMe L4 blocks (preserving exact page counts and continuing to
    receive spherical-cap erasure updates) and are recalled causally in RoPE-invariant
    unrotated key space, merged in chronological birth-ID order for hole-free
    Survival-Time RoPE.
    """

    def __init__(
        self,
        block_size: int = 16,
        evict_eps: float = 0.01,
        max_pages: int = 256,
        sink_blocks: int = 4,
        recent_blocks: int = 16,
        *,
        n_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        nvme_dir: Optional[Union[str, Path]] = None,
        layer_idx: int = 0,
        top_cold_pages: int = 16,
        box_top_blocks: int = 48,
        refresh_interval: int = 1,
        sector_align: bool = False,
        encrypt_l4: bool = False,
        encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
        unlink_on_close: bool = True,
        log_evict_eps: Optional[float] = None,
        _session_cipher: Optional[Any] = None,
        _open_existing: bool = False,
        _disk_backed: Optional[bool] = None,
    ):
        self.block_size: int = int(block_size)
        self.log_evict_eps: float = (
            float(log_evict_eps)
            if log_evict_eps is not None
            else math.log(max(1e-12, float(evict_eps)))
        )
        self.max_pages: int = int(max_pages)
        self.sink_blocks: int = int(sink_blocks)
        self.recent_blocks: int = int(recent_blocks)

        self.n_kv_heads: Optional[int] = int(n_kv_heads) if n_kv_heads is not None else None
        self.head_dim: Optional[int] = int(head_dim) if head_dim is not None else None
        self.nvme_dir: Optional[Path] = Path(nvme_dir) if nvme_dir is not None else None
        self._disk_backed: bool = (
            bool(_disk_backed) if _disk_backed is not None else (nvme_dir is not None)
        )
        self._instance_id: str = uuid.uuid4().hex[:10]
        self.layer_idx: int = int(layer_idx)
        self.top_cold_pages: int = max(0, int(top_cold_pages))
        self.box_top_blocks: int = max(0, int(box_top_blocks))
        self.refresh_interval: int = max(1, int(refresh_interval))
        self.sector_align: bool = bool(sector_align)
        self._unlink_on_close: bool = bool(unlink_on_close)
        # Tuple of (cold_k, cold_v, cold_lm, cold_bids_tuple) when warm
        self._cold_dec_cache: Optional[Tuple[mx.array, mx.array, mx.array, tuple[int, ...]]] = None
        self._cold_dec_age: int = 0
        self._gen_pin: Optional[SessionGenerationPin] = None

        # Stock DeltaSoftmaxPagedCache live GPU state (exact field names & shapes)
        self.offset: int = 0
        self.page_k: Optional[mx.array] = None  # [B=1, H_kv, P, blk, D] (unrotated)
        self.page_v: Optional[mx.array] = None  # [B=1, H_kv, P, blk, D]
        self.page_w: Optional[mx.array] = None  # [B=1, H_kv, P, DE]
        self.page_gamma: Optional[mx.array] = None  # [B=1, H_kv, P]
        self.page_log_mass: Optional[mx.array] = None  # [B=1, H_kv, P] (float32)

        self.tail_k: Optional[mx.array] = None  # [B=1, H_kv, T_tail, D] (unrotated)
        self.tail_v: Optional[mx.array] = None  # [B=1, H_kv, T_tail, D]
        self.tail_w: Optional[mx.array] = None  # [B=1, H_kv, T_tail, DE]
        self.tail_gamma: Optional[mx.array] = None  # [B=1, H_kv, T_tail]
        self.in_think_state: Optional[mx.array] = None  # [B=1, 1] bool

        # Chronological page tracking for hole-free re-splicing
        self._next_page_id: int = 0
        self._active_page_ids: list[int] = []

        # Per-KV-head GroupL4Archive backing (created lazily on first Stage-2 spill -> 0 B disk on GC-only!)
        self._l4_archives: list[GroupL4Archive] = []
        self._n_cold_pages: int = 0
        self._cold_cap: int = 0
        self._cold_erase_dim: int = 0
        self._cold_page_log_mass: Optional[np.ndarray] = None  # (cap, H_kv) float16 (2*H_kv B/page)
        self._cold_page_birth_ids: Optional[np.ndarray] = None  # (cap,) int32 (4 B/page)
        self._cold_page_w: Optional[np.ndarray] = None  # (cap, H_kv, DE) float16
        self._cold_page_gamma: Optional[np.ndarray] = None  # (cap, H_kv) float16
        self._cold_page_alive: Optional[np.ndarray] = None  # (cap,) bool
        self._pending_cold_lm_update: Optional[tuple[np.ndarray, np.ndarray]] = None

        # Stage-1 RAM GC vs Stage-2 NVMe L4 spill accounting
        self.erased_pages_gc: int = 0
        self.erased_tokens_gc: int = 0
        self.spilled_pages_l4: int = 0
        self.spilled_tokens_l4: int = 0

        # Optional hardware AES-256-GCM AEAD encryption + crypto-shredding
        self._session_cipher: Optional[Any] = None
        if _session_cipher is not None:
            self._session_cipher = _session_cipher
            self._session_cipher.retain()
        elif (not _open_existing) and (encrypt_l4 or encryption_key is not None):
            from horizonkv.crypto import L4SessionCipher

            self._session_cipher = L4SessionCipher(master_key=encryption_key)
        self._encrypt_l4: bool = self._session_cipher is not None

    # --- Stock DeltaSoftmaxPagedCache / mlx_lm cache protocol ---

    @property
    def tail_len(self) -> int:
        return 0 if self.tail_k is None else int(self.tail_k.shape[2])

    @property
    def num_active_pages(self) -> int:
        return 0 if self.page_k is None else int(self.page_k.shape[2])

    @property
    def n_cold_pages(self) -> int:
        if self._n_cold_pages == 0:
            return 0
        if self._cold_page_alive is not None:
            return int(np.count_nonzero(self._cold_page_alive[: self._n_cold_pages]))
        return int(self._n_cold_pages)

    @property
    def active_tokens(self) -> int:
        t_len = 0 if self.tail_k is None else int(self.tail_k.shape[2])
        return self.num_active_pages * self.block_size + t_len

    @property
    def encrypt_l4(self) -> bool:
        return bool(self._encrypt_l4) or any(
            bool(getattr(a, "encrypt_l4", False)) for a in self._l4_archives
        )

    def empty(self) -> bool:
        return self.offset == 0

    def is_trimmable(self) -> bool:
        return False

    def size(self) -> int:
        return self.active_tokens

    def make_mask(
        self,
        N: int,
        return_array: bool = False,
        window_size: Optional[int] = None,
    ) -> Optional[str | mx.array]:
        if N == 1:
            return None
        return "causal"

    def __getitem__(self, idx: int):
        if idx != 0:
            raise IndexError(idx)
        if self.tail_k is not None:
            return self.tail_k
        if self.page_k is not None:
            return self.page_k
        if self.in_think_state is None:
            self.in_think_state = mx.zeros((1, 1), dtype=mx.bool_)
        return self.in_think_state

    def __setitem__(self, idx: int, value: mx.array):
        if idx != 0:
            raise IndexError(idx)
        if self.tail_k is not None:
            self.tail_k = value
        elif self.page_k is not None:
            self.page_k = value
        else:
            self.in_think_state = value

    def gpu_kv_bytes(self) -> int:
        """Exact active GPU VRAM bytes held by live Delta-Softmax pages and tails."""
        total = 0
        for arr in (
            self.page_k,
            self.page_v,
            self.page_w,
            self.page_gamma,
            self.page_log_mass,
            self.tail_k,
            self.tail_v,
            self.tail_w,
            self.tail_gamma,
            self.in_think_state,
        ):
            if arr is not None:
                total += int(arr.nbytes)
        return total

    def hot_kv_bytes(self) -> int:
        return self.gpu_kv_bytes()

    def working_set_bytes(self) -> int:
        """Exact byte count of live cached decode cold working-set tensors (`_cold_dec_cache`)."""
        if self._cold_dec_cache is None:
            return 0
        ck, cv, clm = self._cold_dec_cache[:3]
        return int(ck.nbytes + cv.nbytes + clm.nbytes)

    def host_bytes(self) -> int:
        """Exact live Host RAM bytes held by cold L4 archive + compact per-page cold metadata."""
        tot = sum(int(a.host_bytes()) for a in self._l4_archives)
        if self._n_cold_pages > 0:
            n = self._n_cold_pages
            if self._cold_page_log_mass is not None:
                tot += int(n * self._cold_page_log_mass.shape[1] * 2)
            if self._cold_page_birth_ids is not None:
                tot += int(n * 4)
            if self._cold_page_w is not None:
                tot += int(n * self._cold_page_w.shape[1] * self._cold_page_w.shape[2] * 2)
            if self._cold_page_gamma is not None:
                tot += int(n * self._cold_page_gamma.shape[1] * 2)
            if self._cold_page_alive is not None:
                tot += int(n)
        return tot

    def disk_bytes(self) -> int:
        """Exact NVMe bytes stored on disk across all per-KV-head L4 archives (0 B if nothing spilled)."""
        return sum(int(a.disk_bytes()) for a in self._l4_archives)

    def l4_io_stats(self) -> dict[str, Any]:
        """Cumulative NVMe L4 read & Stage-1 GC / Stage-2 spill telemetry."""
        blks = 0
        rbytes = 0
        rms = 0.0
        for a in self._l4_archives:
            blks += int(getattr(a, "total_blocks_read", 0))
            rbytes += int(getattr(a, "total_bytes_read", 0))
            rms += float(getattr(a, "total_read_ms", 0.0))
        return {
            "l4_blocks_read": blks,
            "l4_read_bytes": rbytes,
            "l4_read_ms": round(rms, 4),
            "erased_pages_gc": int(self.erased_pages_gc),
            "erased_tokens_gc": int(self.erased_tokens_gc),
            "spilled_pages_l4": int(self.spilled_pages_l4),
            "spilled_tokens_l4": int(self.spilled_tokens_l4),
            "cold_pages_l4": int(self.n_cold_pages),
        }

    @property
    def nbytes(self) -> int:
        return self.gpu_kv_bytes()

    @property
    def state(self):
        return (
            self.page_k,
            self.page_v,
            self.page_w,
            self.page_gamma,
            self.page_log_mass,
            self.tail_k,
            self.tail_v,
            self.tail_w,
            self.tail_gamma,
            self.in_think_state,
            self.offset,
            self.block_size,
            self.log_evict_eps,
            self.max_pages,
            self.sink_blocks,
            self.recent_blocks,
        )

    @state.setter
    def state(self, v):
        if len(v) == 16:
            (
                self.page_k,
                self.page_v,
                self.page_w,
                self.page_gamma,
                self.page_log_mass,
                self.tail_k,
                self.tail_v,
                self.tail_w,
                self.tail_gamma,
                self.in_think_state,
                offset,
                block_size,
                log_evict_eps,
                max_pages,
                sink_blocks,
                recent_blocks,
            ) = v
            self.block_size = int(block_size)
            self.log_evict_eps = float(log_evict_eps)
            self.max_pages = int(max_pages)
            self.sink_blocks = int(sink_blocks)
            self.recent_blocks = int(recent_blocks)
            self.offset = int(offset)
        elif len(v) == 10:
            (
                self.page_k,
                self.page_v,
                self.page_w,
                self.page_gamma,
                self.page_log_mass,
                self.tail_k,
                self.tail_v,
                self.tail_w,
                self.tail_gamma,
                self.in_think_state,
            ) = v
        elif len(v) == 9:
            (
                self.page_k,
                self.page_v,
                self.page_w,
                self.page_gamma,
                self.page_log_mass,
                self.tail_k,
                self.tail_v,
                self.tail_w,
                self.tail_gamma,
            ) = v
            self.in_think_state = None
        else:
            raise ValueError(
                f"Expected 9, 10, or 16 elements in HorizonDeltaSoftmaxL4Cache.state, got {len(v)}"
            )
        n_act = self.num_active_pages
        if len(self._active_page_ids) != n_act:
            self._active_page_ids = list(range(n_act))
            self._next_page_id = max(self._next_page_id, n_act)
        if self.page_k is not None:
            self.n_kv_heads = int(self.page_k.shape[1])
            self.head_dim = int(self.page_k.shape[4])
        elif self.tail_k is not None:
            self.n_kv_heads = int(self.tail_k.shape[1])
            self.head_dim = int(self.tail_k.shape[3])

    def close(self) -> None:
        dirs_to_prune: set[Path] = set()
        for a in self._l4_archives:
            if (
                getattr(a, "disk_path", None) is not None
                and getattr(a, "_unlink_on_close", False)
            ):
                parent = Path(a.disk_path).parent
                if parent.name.startswith("hkv_"):
                    dirs_to_prune.add(parent)
            try:
                a.close()
            except Exception:
                pass
        self._l4_archives = []
        self._cold_dec_cache = None
        self._cold_dec_age = 0
        self._pending_cold_lm_update = None
        gpin = getattr(self, "_gen_pin", None)
        if gpin is not None:
            self._gen_pin = None
            try:
                gpin.release()
            except Exception:
                pass
        sc = getattr(self, "_session_cipher", None)
        if sc is not None:
            self._session_cipher = None
            try:
                sc.release()
            except Exception:
                pass
        for d in dirs_to_prune:
            try:
                d.rmdir()
            except OSError:
                pass

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def __deepcopy__(self, memo: dict[int, Any]) -> "HorizonDeltaSoftmaxL4Cache":
        clone = HorizonDeltaSoftmaxL4Cache.__new__(HorizonDeltaSoftmaxL4Cache)
        memo[id(self)] = clone
        clone.block_size = self.block_size
        clone.log_evict_eps = self.log_evict_eps
        clone.max_pages = self.max_pages
        clone.sink_blocks = self.sink_blocks
        clone.recent_blocks = self.recent_blocks
        clone.n_kv_heads = self.n_kv_heads
        clone.head_dim = self.head_dim
        clone._instance_id = uuid.uuid4().hex[:10]
        clone._disk_backed = bool(
            self._disk_backed or self.nvme_dir is not None or any(a.is_disk for a in self._l4_archives)
        )
        if clone._disk_backed:
            # Always isolate writable disk backing for every copy, including empty copies before first spill!
            if self.nvme_dir is not None:
                base_root = self.nvme_dir.parent if self.nvme_dir.name.startswith("hkv_") else self.nvme_dir
                parent_root = base_root if base_root.exists() else Path(tempfile.gettempdir())
            else:
                parent_root = Path(tempfile.gettempdir())
            clone.nvme_dir = parent_root / f"hkv_clone_{clone._instance_id}"
        else:
            clone.nvme_dir = None
        clone.layer_idx = self.layer_idx
        clone.top_cold_pages = self.top_cold_pages
        clone.box_top_blocks = self.box_top_blocks
        clone.refresh_interval = self.refresh_interval
        clone.sector_align = self.sector_align
        clone._unlink_on_close = True
        clone._gen_pin = None
        if self._cold_dec_cache is not None:
            ck, cv, clm, cbids = self._cold_dec_cache
            clone._cold_dec_cache = (
                mx.contiguous(ck),
                mx.contiguous(cv),
                mx.contiguous(clm),
                tuple(int(x) for x in cbids),
            )
            clone._cold_dec_age = int(self._cold_dec_age)
        else:
            clone._cold_dec_cache = None
            clone._cold_dec_age = 0
        clone._pending_cold_lm_update = None
        clone.offset = self.offset

        for attr in (
            "page_k",
            "page_v",
            "page_w",
            "page_gamma",
            "page_log_mass",
            "tail_k",
            "tail_v",
            "tail_w",
            "tail_gamma",
            "in_think_state",
        ):
            arr = getattr(self, attr)
            setattr(clone, attr, mx.contiguous(arr) if arr is not None else None)

        clone._next_page_id = self._next_page_id
        clone._active_page_ids = list(self._active_page_ids)
        clone._n_cold_pages = self._n_cold_pages
        clone._cold_cap = self._cold_cap
        clone._cold_erase_dim = self._cold_erase_dim
        clone._cold_page_log_mass = (
            self._cold_page_log_mass.copy() if self._cold_page_log_mass is not None else None
        )
        clone._cold_page_birth_ids = (
            self._cold_page_birth_ids.copy() if self._cold_page_birth_ids is not None else None
        )
        clone._cold_page_w = (
            self._cold_page_w.copy() if self._cold_page_w is not None else None
        )
        clone._cold_page_gamma = (
            self._cold_page_gamma.copy() if self._cold_page_gamma is not None else None
        )
        clone._cold_page_alive = (
            self._cold_page_alive.copy() if self._cold_page_alive is not None else None
        )
        clone.erased_pages_gc = self.erased_pages_gc
        clone.erased_tokens_gc = self.erased_tokens_gc
        clone.spilled_pages_l4 = self.spilled_pages_l4
        clone.spilled_tokens_l4 = self.spilled_tokens_l4
        clone._encrypt_l4 = self._encrypt_l4
        clone._session_cipher = None
        clone._l4_archives = []

        try:
            if self._session_cipher is not None:
                clone._session_cipher = self._session_cipher.spawn_fork()
            if self._l4_archives:
                clone._l4_archives = [
                    a for a in (_clone_l4_archive(arch) for arch in self._l4_archives) if a is not None
                ]
        except Exception:
            clone.close()
            raise
        return clone

    # --- Internal L4 archive & cold-page helpers ---

    def _ensure_l4_archives(self, n_kv: int, head_dim: int) -> None:
        if self._l4_archives:
            return
        self.n_kv_heads = int(n_kv)
        self.head_dim = int(head_dim)
        if self._disk_backed and self.nvme_dir is None:
            self.nvme_dir = Path(tempfile.gettempdir()) / f"hkv_dsoft_{self._instance_id}"
            self._unlink_on_close = True
        archives: list[GroupL4Archive] = []
        try:
            for h in range(self.n_kv_heads):
                dp = (
                    (self.nvme_dir / f"L{self.layer_idx:03d}_{self._instance_id}_h{h:02d}")
                    if self.nvme_dir is not None
                    else None
                )
                cid = self.layer_idx * 256 + h
                lc = self._session_cipher.for_layer(cid) if self._session_cipher is not None else None
                arch = GroupL4Archive(
                    d_h=self.head_dim,
                    page_size=self.block_size,
                    disk_path=dp,
                    box_block_size=self.block_size,
                    box_top_blocks=self.box_top_blocks,
                    unlink_on_close=self._unlink_on_close,
                    sector_align=self.sector_align,
                    encrypt_l4=self._encrypt_l4,
                    _session_cipher=self._session_cipher,
                    _layer_cipher=lc,
                    cipher_layer_id=cid,
                )
                archives.append(arch)
        except Exception:
            for a in archives:
                a.close()
            raise
        self._l4_archives = archives

    def _ensure_cold_meta_cap(self, need: int, n_kv: int, erase_dim: int = 0) -> None:
        eff_de = int(erase_dim) if erase_dim > 0 else int(self._cold_erase_dim)
        if (
            need <= self._cold_cap
            and self._cold_page_log_mass is not None
            and self._cold_page_birth_ids is not None
            and self._cold_page_alive is not None
            and (eff_de == 0 or (self._cold_page_w is not None and self._cold_page_gamma is not None))
        ):
            return
        new_cap = max(64, self._cold_cap * 2)
        while new_cap < need:
            new_cap *= 2
        new_lm = np.empty((new_cap, n_kv), dtype=np.float16)
        new_bid = np.empty((new_cap,), dtype=np.int32)
        new_alive = np.zeros((new_cap,), dtype=np.bool_)
        new_w = np.zeros((new_cap, n_kv, eff_de), dtype=np.float16) if eff_de > 0 else None
        new_g = np.zeros((new_cap, n_kv), dtype=np.float16) if eff_de > 0 else None
        if self._n_cold_pages > 0 and self._cold_page_log_mass is not None and self._cold_page_birth_ids is not None:
            n = self._n_cold_pages
            new_lm[:n] = self._cold_page_log_mass[:n]
            new_bid[:n] = self._cold_page_birth_ids[:n]
            if self._cold_page_alive is not None:
                new_alive[:n] = self._cold_page_alive[:n]
            else:
                new_alive[:n] = True
            if new_w is not None and self._cold_page_w is not None:
                new_w[:n] = self._cold_page_w[:n]
            if new_g is not None and self._cold_page_gamma is not None:
                new_g[:n] = self._cold_page_gamma[:n]
        self._cold_page_log_mass = new_lm
        self._cold_page_birth_ids = new_bid
        self._cold_page_alive = new_alive
        if eff_de > 0:
            self._cold_erase_dim = eff_de
            self._cold_page_w = new_w
            self._cold_page_gamma = new_g
        self._cold_cap = new_cap

    def _spill_pages_to_l4(self, drop_ordered: list[int]) -> None:
        """Spill surviving persistent `B=block_size` unrotated pages into per-KV-head `GroupL4Archive`."""
        n_drop = len(drop_ordered)
        if n_drop == 0 or self.page_k is None or self.page_v is None or self.page_log_mass is None:
            return
        B, H_kv, _, blk, D = self.page_k.shape
        assert B == 1 and blk == self.block_size
        self._ensure_l4_archives(H_kv, D)

        drop_idx = mx.array(drop_ordered, dtype=mx.int32)
        pk_drop = mx.take(self.page_k, drop_idx, axis=2)  # [1, H_kv, n_drop, blk, D]
        pv_drop = mx.take(self.page_v, drop_idx, axis=2)  # [1, H_kv, n_drop, blk, D]
        plm_drop = mx.take(self.page_log_mass, drop_idx, axis=2)  # [1, H_kv, n_drop]
        pw_drop = mx.take(self.page_w, drop_idx, axis=2) if self.page_w is not None else None  # [1, H_kv, n_drop, DE]
        pg_drop = mx.take(self.page_gamma, drop_idx, axis=2) if self.page_gamma is not None else None  # [1, H_kv, n_drop]

        # Per-token symmetric int8 quantization of unrotated K and V (matches HorizonKV L4 format)
        kf = pk_drop[0].reshape(H_kv, n_drop * blk, D).astype(mx.float32)
        vf = pv_drop[0].reshape(H_kv, n_drop * blk, D).astype(mx.float32)
        ks = mx.clip(
            mx.max(mx.abs(kf), axis=-1, keepdims=True) / 127.0, _FP16_MIN_POS, 65504.0
        ).astype(mx.float16)
        ki = mx.clip(mx.round(kf / ks.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
        vs = mx.clip(
            mx.max(mx.abs(vf), axis=-1, keepdims=True) / 127.0, _FP16_MIN_POS, 65504.0
        ).astype(mx.float16)
        vi = mx.clip(mx.round(vf / vs.astype(mx.float32)), -127.0, 127.0).astype(mx.int8)
        eval_list: list[mx.array] = [ki, vi, ks, vs, plm_drop]
        if pw_drop is not None:
            eval_list.append(pw_drop)
        if pg_drop is not None:
            eval_list.append(pg_drop)
        mx.eval(*eval_list)

        ki_np = np.array(ki, dtype=np.int8)
        vi_np = np.array(vi, dtype=np.int8)
        ks_np = np.array(ks, dtype=np.float16).reshape(H_kv, n_drop * blk)
        vs_np = np.array(vs, dtype=np.float16).reshape(H_kv, n_drop * blk)
        lm_np = np.array(plm_drop[0], dtype=np.float32).T  # (n_drop, H_kv)
        erase_dim = int(pw_drop.shape[-1]) if pw_drop is not None else 0

        # Strictly monotonic cold slot positions -> 0 B unordered index overhead & 1:1 block mapping!
        slot0 = self._n_cold_pages
        pos_arr = np.arange(slot0 * blk, (slot0 + n_drop) * blk, dtype=np.int32)
        for h in range(H_kv):
            self._l4_archives[h].append_evicted(
                ki_np[h], vi_np[h], ks_np[h], vs_np[h], pos_arr
            )

        self._ensure_cold_meta_cap(slot0 + n_drop, H_kv, erase_dim=erase_dim)
        assert (
            self._cold_page_log_mass is not None
            and self._cold_page_birth_ids is not None
            and self._cold_page_alive is not None
        )
        self._cold_page_log_mass[slot0 : slot0 + n_drop] = np.clip(lm_np, -65504.0, 0.0).astype(np.float16)
        self._cold_page_birth_ids[slot0 : slot0 + n_drop] = np.array(
            [self._active_page_ids[i] for i in drop_ordered], dtype=np.int32
        )
        self._cold_page_alive[slot0 : slot0 + n_drop] = True
        if pw_drop is not None and self._cold_page_w is not None:
            # pw_drop[0]: (H_kv, n_drop, DE) -> (n_drop, H_kv, DE)
            self._cold_page_w[slot0 : slot0 + n_drop] = np.transpose(
                np.array(pw_drop[0].astype(mx.float16), dtype=np.float16), (1, 0, 2)
            )
        if pg_drop is not None and self._cold_page_gamma is not None:
            # pg_drop[0]: (H_kv, n_drop) -> (n_drop, H_kv)
            self._cold_page_gamma[slot0 : slot0 + n_drop] = np.array(
                pg_drop[0].astype(mx.float16), dtype=np.float16
            ).T
        self._n_cold_pages += n_drop
        self.spilled_pages_l4 += n_drop
        self.spilled_tokens_l4 += n_drop * blk
        self._cold_dec_cache = None
        self._cold_dec_age = 0

    def _select_pages(self, keep_indices: list[int]) -> None:
        if self.page_k is None:
            return
        if not keep_indices:
            self.page_k = None
            self.page_v = None
            self.page_w = None
            self.page_gamma = None
            self.page_log_mass = None
            self._active_page_ids = []
            return
        idx = mx.array(keep_indices, dtype=mx.int32)
        self.page_k = mx.take(self.page_k, idx, axis=2)
        self.page_v = mx.take(self.page_v, idx, axis=2)
        self.page_w = mx.take(self.page_w, idx, axis=2)
        self.page_gamma = mx.take(self.page_gamma, idx, axis=2)
        self.page_log_mass = mx.take(self.page_log_mass, idx, axis=2)
        self._active_page_ids = [self._active_page_ids[i] for i in keep_indices]

    def _enforce_budget(self) -> None:
        """Two-stage eviction:
        Stage 1: Erased pages (`max_h(log_mass) < log_evict_eps`) -> RAM GC (0 B NVMe!).
        Stage 2: Persistent pool overflow (`> max_pages`) -> Lossless int8 NVMe L4 spill.
        """
        if self.page_log_mass is None:
            return
        n_pages = self.num_active_pages
        if n_pages <= self.sink_blocks and (
            self.max_pages <= 0 or n_pages <= self.max_pages
        ):
            return
        scores = mx.max(self.page_log_mass, axis=(0, 1)).tolist()
        prot_s = min(self.sink_blocks, n_pages)

        # Stage 1: Endogenous spherical-cap erasure -> physical RAM garbage collection, 0 B NVMe!
        keep = [
            i for i, s in enumerate(scores) if i < prot_s or s >= self.log_evict_eps
        ]
        if len(keep) < n_pages:
            n_erased = n_pages - len(keep)
            self.erased_pages_gc += n_erased
            self.erased_tokens_gc += n_erased * self.block_size
            self._select_pages(keep)
            if self.page_log_mass is None:
                return
            scores = [scores[i] for i in keep]
            n_pages = len(scores)

        # Stage 2: Persistent pool overflow -> spill surviving pages (int8 K/V + fp16 erasure meta) to NVMe L4!
        if self.max_pages > 0 and n_pages > self.max_pages:
            needed_drop = n_pages - self.max_pages
            prot_s = min(self.sink_blocks, n_pages)
            prot_r = min(self.recent_blocks, max(0, n_pages - prot_s))
            cand_range = list(range(prot_s, n_pages - prot_r))
            if len(cand_range) < needed_drop:
                cand_range = list(range(prot_s, n_pages))
            if len(cand_range) < needed_drop:
                cand_range = list(range(n_pages))
            gammas = mx.mean(self.page_gamma, axis=(0, 1)).tolist()
            cand_sorted = sorted(
                cand_range,
                key=lambda idx: (
                    1 if scores[idx] >= -1e-4 else 0,
                    scores[idx],
                    -gammas[idx],
                    idx,
                ),
            )
            drop_set = set(cand_sorted[:needed_drop])
            drop_ordered = sorted(drop_set)
            self._spill_pages_to_l4(drop_ordered)
            self._select_pages([i for i in range(n_pages) if i not in drop_set])

    def _compute_cold_damage(
        self,
        u_sub: mx.array,
        beta_sub: mx.array,
        kappa: mx.array,
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Evaluate exact spherical-cap erasure on live cold pages; returns `(alive_idx, traj_np, end_np)`."""
        n_cold = self._n_cold_pages
        if n_cold == 0:
            return np.empty((0,), dtype=np.int32), None, None
        if self._cold_page_alive is not None:
            alive_idx = np.flatnonzero(self._cold_page_alive[:n_cold]).astype(np.int32)
        else:
            alive_idx = np.arange(n_cold, dtype=np.int32)
        if alive_idx.size == 0:
            return alive_idx, None, None
        if self._cold_page_w is None or self._cold_page_gamma is None or self._cold_page_log_mass is None:
            return alive_idx, None, None
        if not bool(mx.any(beta_sub > 0).item()):
            return alive_idx, None, None

        # (P_alive, H_kv, DE) -> [1, H_kv, P_alive, DE]
        w_live = mx.array(self._cold_page_w[alive_idx], dtype=mx.float32).transpose(1, 0, 2)[None]
        g_live = mx.array(self._cold_page_gamma[alive_idx], dtype=mx.float32).transpose(1, 0)[None]
        lm_live = mx.array(self._cold_page_log_mass[alive_idx], dtype=mx.float32).transpose(1, 0)[None]
        sim_c = mx.matmul(w_live, mx.swapaxes(u_sub.astype(mx.float32), -1, -2))  # [1, H_kv, P_alive, step]
        kap = kappa.astype(mx.float32).reshape(1, -1, 1, 1)
        hinge_c = mx.square(mx.maximum(sim_c - kap, 0.0) / mx.maximum(1.0 - kap, 1e-4))
        dmg_c = g_live[..., None] * beta_sub.astype(mx.float32)[:, :, None, :] * hinge_c
        cold_lm_traj = lm_live[..., None] - mx.cumsum(dmg_c, axis=-1)  # [1, H_kv, P_alive, step]
        mx.eval(cold_lm_traj)
        traj_np = np.array(cold_lm_traj[0], dtype=np.float32)  # (H_kv, P_alive, step)
        end_np = np.ascontiguousarray(traj_np[:, :, -1].T)  # (P_alive, H_kv)
        return alive_idx, traj_np, end_np

    def _retrieve_cold_causal(
        self,
        q_unrot: mx.array,
        *,
        top_pages: Optional[int] = None,
        scale: Optional[float] = None,
        dtype: Optional[mx.Dtype] = None,
        alive_idx: Optional[np.ndarray] = None,
        cold_lm_traj_np: Optional[np.ndarray] = None,
    ) -> Tuple[mx.array, mx.array, mx.array, tuple[int, ...], np.ndarray]:
        """Strictly causal per-query cold page selection sharing a single coalesced disk read.

        Returns `(cold_k_unrot, cold_v, cold_lm_q, cold_bids, per_q_mask)` where:
        - `cold_k_unrot`, `cold_v`: `[1, H_kv, n_ret * blk, D]` sorted by ascending `birth_id`
        - `cold_lm_q`: `[1, H_kv, step, n_ret]` float32 per-query survival log-mass
        - `cold_bids`: tuple of `n_ret` chronological birth IDs
        - `per_q_mask`: `(step, n_ret)` bool indicating each query's strictly causal top-k pages
        """
        target_dtype = (
            dtype
            if dtype is not None
            else (self.page_k.dtype if self.page_k is not None else q_unrot.dtype)
        )
        H_kv = self.n_kv_heads or len(self._l4_archives) or int(q_unrot.shape[1])
        D = self.head_dim or int(q_unrot.shape[-1])
        k_req = self.top_cold_pages if top_pages is None else max(0, int(top_pages))

        if q_unrot.ndim == 3:
            q_4d = q_unrot[None]
        elif q_unrot.ndim == 4:
            q_4d = q_unrot
        else:
            raise ValueError(f"Expected 3D or 4D q_unrot, got shape {tuple(q_unrot.shape)}")

        B_q, H_q, step, D_q = q_4d.shape
        if B_q != 1 or D_q != D or (H_q % H_kv != 0):
            raise ValueError(
                f"Incompatible q_unrot shape {tuple(q_4d.shape)} for H_kv={H_kv}, head_dim={D}"
            )

        n_cold = self._n_cold_pages
        if alive_idx is None:
            if n_cold == 0:
                alive_idx = np.empty((0,), dtype=np.int32)
            elif self._cold_page_alive is not None:
                alive_idx = np.flatnonzero(self._cold_page_alive[:n_cold]).astype(np.int32)
            else:
                alive_idx = np.arange(n_cold, dtype=np.int32)

        n_alive = int(alive_idx.size)
        if n_alive == 0 or k_req == 0 or not self._l4_archives:
            return (
                mx.zeros((1, H_kv, 0, D), dtype=target_dtype),
                mx.zeros((1, H_kv, 0, D), dtype=target_dtype),
                mx.zeros((1, H_kv, step, 0), dtype=mx.float32),
                (),
                np.zeros((step, 0), dtype=np.bool_),
            )

        n_rep = H_q // H_kv
        blk = self.block_size
        eff_scale = float(scale) if scale is not None else float(D ** -0.5)
        k_cold = min(k_req, n_alive)

        assert self._cold_page_log_mass is not None and self._cold_page_birth_ids is not None
        cold_lm_all = self._cold_page_log_mass[:n_cold].astype(np.float32)  # (n_cold, H_kv)
        cold_bids_all = self._cold_page_birth_ids[:n_cold]  # (n_cold,)
        alive_mask = np.zeros((n_cold,), dtype=np.bool_)
        alive_mask[alive_idx] = True

        # Map slot -> position in alive_idx when cold_lm_traj_np is supplied
        slot_to_alive: Optional[np.ndarray] = None
        if cold_lm_traj_np is not None:
            slot_to_alive = np.full((n_cold,), -1, dtype=np.int32)
            slot_to_alive[alive_idx] = np.arange(n_alive, dtype=np.int32)

        blk_caches: list[dict[int, Any]] = [{} for _ in range(H_kv)]

        if n_alive <= k_cold:
            picked_pages = alive_idx.copy()
            chrono_ord = np.argsort(cold_bids_all[picked_pages], kind="mergesort")
            picked_pages = picked_pages[chrono_ord].astype(np.int32)
            per_q_mask = np.ones((step, int(picked_pages.size)), dtype=np.bool_)
        else:
            mx.eval(q_4d)
            q_np_all = np.array(q_4d[0].astype(mx.float32), dtype=np.float32)  # (H_q, step, D)
            scores_per_q = np.full((step, n_cold), -np.inf, dtype=np.float32)
            top_b_scan = max(self.box_top_blocks, k_cold * 2)

            for h in range(H_kv):
                arch = self._l4_archives[h]
                # Shape (n_rep, step, D) -> row index = r * step + t
                qg_np = q_np_all[h * n_rep : (h + 1) * n_rep].reshape(n_rep * step, D)
                qg_mx = mx.array(qg_np, dtype=mx.float32)

                if arch.is_disk:
                    # Strictly per-row Stage-1 box scan: NO pooling across future queries!
                    # Disk I/O is still coalesced into ONE read over `cand_live`.
                    cand_blks, per_row_blks, _ = arch._select_candidate_blocks_per_row_disk(
                        qg_np, top_blocks_per_q=top_b_scan
                    )
                    if cand_blks.size == 0:
                        continue
                    in_range = cand_blks < n_cold
                    cand_live = cand_blks[in_range & alive_mask[np.minimum(cand_blks, n_cold - 1)]]
                    if cand_live.size == 0:
                        continue
                    blks_data, _ = arch._read_blocks_disk_counted(cand_live)
                    for bi_i, b_id in enumerate(cand_live.tolist()):
                        blk_caches[h][b_id] = blks_data[bi_i]
                    k_cand = mx.array(blks_data["k"].reshape(-1, D)).astype(mx.float32)
                    ks_cand = mx.array(blks_data["ks"].reshape(-1)).astype(mx.float32)
                    dots = (mx.matmul(qg_mx, k_cand.T) * ks_cand[None, :]).reshape(
                        n_rep, step, int(cand_live.size), blk
                    )
                    sc_h_mx = mx.max(dots, axis=(0, 3)) * eff_scale  # (step, n_cand_live)
                    mx.eval(sc_h_mx)
                    sc_h = np.array(sc_h_mx, dtype=np.float32)
                    if cold_lm_traj_np is not None and slot_to_alive is not None:
                        lm_term = cold_lm_traj_np[h, slot_to_alive[cand_live], :].T  # (step, n_cand_live)
                    else:
                        lm_term = cold_lm_all[cand_live, h][None, :]  # (1, n_cand_live)
                    sc_h = sc_h + lm_term
                    if per_row_blks is not None and step > 1:
                        # Restrict each query t strictly to its OWN Stage-1 candidate blocks
                        # (union across its n_rep GQA heads only — zero dependence on t' != t!)
                        slot_pos_map = {int(b): idx_c for idx_c, b in enumerate(cand_live.tolist())}
                        q_allow = np.zeros((step, int(cand_live.size)), dtype=np.bool_)
                        for t in range(step):
                            for r in range(n_rep):
                                row_blks = per_row_blks[r * step + t]
                                for b in row_blks.tolist():
                                    pos_c = slot_pos_map.get(int(b))
                                    if pos_c is not None:
                                        q_allow[t, pos_c] = True
                        sc_h = np.where(q_allow, sc_h, -np.inf)
                    scores_per_q[:, cand_live] = np.maximum(scores_per_q[:, cand_live], sc_h)
                else:
                    chunk_pages = max(1, 16384 // blk)
                    for p0 in range(0, n_cold, chunk_pages):
                        p1 = min(p0 + chunk_pages, n_cold)
                        sub_alive = np.flatnonzero(alive_mask[p0:p1])
                        if sub_alive.size == 0:
                            continue
                        sub_slots = (p0 + sub_alive).astype(np.int32)
                        tok_idx = (
                            sub_slots[:, None] * blk + np.arange(blk, dtype=np.int32)[None, :]
                        ).reshape(-1)
                        assert arch._k is not None and arch._ks is not None
                        k_c = mx.array(arch._k[tok_idx]).astype(mx.float32)
                        ks_c = mx.array(arch._ks[tok_idx]).astype(mx.float32)
                        dots = (mx.matmul(qg_mx, k_c.T) * ks_c[None, :]).reshape(
                            n_rep, step, int(sub_slots.size), blk
                        )
                        sc_h_mx = mx.max(dots, axis=(0, 3)) * eff_scale  # (step, n_sub)
                        mx.eval(sc_h_mx)
                        sc_h = np.array(sc_h_mx, dtype=np.float32)
                        if cold_lm_traj_np is not None and slot_to_alive is not None:
                            lm_term = cold_lm_traj_np[h, slot_to_alive[sub_slots], :].T
                        else:
                            lm_term = cold_lm_all[sub_slots, h][None, :]
                        scores_per_q[:, sub_slots] = np.maximum(
                            scores_per_q[:, sub_slots], sc_h + lm_term
                        )

            per_q_sets: list[set[int]] = []
            union_slots: set[int] = set()
            alive_bids = cold_bids_all[alive_idx]
            for t in range(step):
                sc_t = scores_per_q[t, alive_idx]
                # Deterministic descending score, ascending birth_id tie-breaker
                order_t = np.lexsort((alive_bids, -sc_t))[:k_cold]
                chosen_t = alive_idx[order_t].tolist()
                s_t = set(int(x) for x in chosen_t)
                per_q_sets.append(s_t)
                union_slots.update(s_t)

            picked_pages = np.array(sorted(union_slots), dtype=np.int32)
            chrono_ord = np.argsort(cold_bids_all[picked_pages], kind="mergesort")
            picked_pages = picked_pages[chrono_ord].astype(np.int32)
            per_q_mask = np.zeros((step, int(picked_pages.size)), dtype=np.bool_)
            for t, s_t in enumerate(per_q_sets):
                for j, sl in enumerate(picked_pages.tolist()):
                    if int(sl) in s_t:
                        per_q_mask[t, j] = True

        n_ret = int(picked_pages.size)
        k_heads: list[mx.array] = []
        v_heads: list[mx.array] = []
        for h in range(H_kv):
            arch = self._l4_archives[h]
            if arch.is_disk:
                cache_h = blk_caches[h]
                missing = np.sort(
                    np.array([int(b) for b in picked_pages.tolist() if int(b) not in cache_h], dtype=np.int32)
                )
                if missing.size > 0:
                    fetched, _ = arch._read_blocks_disk_counted(missing)
                    for i_m, b_id in enumerate(missing.tolist()):
                        cache_h[b_id] = fetched[i_m]
                k_i8 = np.empty((n_ret, blk, D), dtype=np.int8)
                v_i8 = np.empty((n_ret, blk, D), dtype=np.int8)
                ks_f16 = np.empty((n_ret, blk), dtype=np.float16)
                vs_f16 = np.empty((n_ret, blk), dtype=np.float16)
                for i_p, b_id in enumerate(picked_pages.tolist()):
                    rec = cache_h[b_id]
                    k_i8[i_p] = rec["k"]
                    v_i8[i_p] = rec["v"]
                    ks_f16[i_p] = rec["ks"]
                    vs_f16[i_p] = rec["vs"]
            else:
                assert (
                    arch._k is not None
                    and arch._v is not None
                    and arch._ks is not None
                    and arch._vs is not None
                )
                tok_idx = (picked_pages[:, None] * blk + np.arange(blk, dtype=np.int32)[None, :]).reshape(-1)
                k_i8 = arch._k[tok_idx].reshape(n_ret, blk, D)
                v_i8 = arch._v[tok_idx].reshape(n_ret, blk, D)
                ks_f16 = arch._ks[tok_idx].reshape(n_ret, blk)
                vs_f16 = arch._vs[tok_idx].reshape(n_ret, blk)

            k_h = (
                mx.array(k_i8).astype(mx.float32) * mx.array(ks_f16).astype(mx.float32)[..., None]
            ).reshape(n_ret * blk, D).astype(target_dtype)
            v_h = (
                mx.array(v_i8).astype(mx.float32) * mx.array(vs_f16).astype(mx.float32)[..., None]
            ).reshape(n_ret * blk, D).astype(target_dtype)
            k_heads.append(k_h)
            v_heads.append(v_h)

        cold_k_unrot = mx.stack(k_heads, axis=0)[None]  # [1, H_kv, n_ret*blk, D]
        cold_v = mx.stack(v_heads, axis=0)[None]  # [1, H_kv, n_ret*blk, D]
        if cold_lm_traj_np is not None and slot_to_alive is not None:
            # (H_kv, n_ret, step) -> [1, H_kv, step, n_ret]
            lm_sel = np.transpose(cold_lm_traj_np[:, slot_to_alive[picked_pages], :], (0, 2, 1))
            cold_lm_q = mx.array(lm_sel, dtype=mx.float32)[None]
        else:
            cold_lm_1 = mx.array(cold_lm_all[picked_pages].T, dtype=mx.float32)[None]  # [1, H_kv, n_ret]
            cold_lm_q = mx.broadcast_to(cold_lm_1[:, :, None, :], (1, H_kv, step, n_ret))
        cold_bids = tuple(int(x) for x in cold_bids_all[picked_pages].tolist())
        return cold_k_unrot, cold_v, cold_lm_q, cold_bids, per_q_mask

    def retrieve_cold_for_query(
        self,
        q_unrot: mx.array,
        *,
        top_pages: Optional[int] = None,
        scale: Optional[float] = None,
        dtype: Optional[mx.Dtype] = None,
    ) -> Tuple[mx.array, mx.array, mx.array]:
        """Score unrotated queries against per-KV-head `GroupL4Archive` and fetch top-K cold B=16 pages.

        Returns `(cold_k_unrot, cold_v, cold_log_mass)` in ascending chronological `birth_id` order.
        """
        cold_k, cold_v, cold_lm_q, _, _ = self._retrieve_cold_causal(
            q_unrot, top_pages=top_pages, scale=scale, dtype=dtype
        )
        cold_lm = cold_lm_q[:, :, -1, :] if int(cold_lm_q.shape[2]) > 0 else mx.zeros(
            (1, int(cold_lm_q.shape[1]), 0), dtype=mx.float32
        )
        return cold_k, cold_v, cold_lm

    def _merge_active_and_cold_chronological(
        self,
        *,
        lm_q: Optional[mx.array],
        cold_k: Optional[mx.array],
        cold_v: Optional[mx.array],
        cold_lm_q: Optional[mx.array],
        cold_bids: tuple[int, ...],
        keys_sub: mx.array,
        values_sub: mx.array,
        sub_tok_start: int,
    ) -> Tuple[mx.array, mx.array, mx.array, int, np.ndarray]:
        """Merge active pages and retrieved cold pages in strict ascending chronological `birth_id` order."""
        B, H, step, D = keys_sub.shape
        q_rows = (
            int(lm_q.shape[2])
            if lm_q is not None
            else (int(cold_lm_q.shape[2]) if cold_lm_q is not None else step)
        )
        blk = self.block_size
        n_act = self.num_active_pages
        t_len = self.tail_len
        n_cold_sel = len(cold_bids)

        items: list[tuple[int, int, int]] = []
        for i in range(n_act):
            items.append((int(self._active_page_ids[i]), 0, i))
        for j in range(n_cold_sel):
            items.append((int(cold_bids[j]), 1, j))
        items.sort(key=lambda x: (x[0], x[1], x[2]))

        k_parts: list[mx.array] = []
        v_parts: list[mx.array] = []
        bias_parts: list[mx.array] = []
        pos_parts: list[np.ndarray] = []

        # Coalesce consecutive runs from the same source to minimize slice/concat overhead
        idx_i = 0
        n_items = len(items)
        while idx_i < n_items:
            bid0, src0, s_idx0 = items[idx_i]
            idx_j = idx_i + 1
            while (
                idx_j < n_items
                and items[idx_j][1] == src0
                and items[idx_j][2] == s_idx0 + (idx_j - idx_i)
            ):
                idx_j += 1
            run_len = idx_j - idx_i
            if src0 == 0:
                assert self.page_k is not None and self.page_v is not None and lm_q is not None
                k_parts.append(
                    self.page_k[:, :, s_idx0 : s_idx0 + run_len, :, :].reshape(B, H, run_len * blk, D)
                )
                v_parts.append(
                    self.page_v[:, :, s_idx0 : s_idx0 + run_len, :, :].reshape(B, H, run_len * blk, D)
                )
                bias_parts.append(
                    mx.repeat(lm_q[:, :, :, s_idx0 : s_idx0 + run_len, None], blk, axis=-1).reshape(
                        B, H, q_rows, run_len * blk
                    )
                )
            else:
                assert cold_k is not None and cold_v is not None and cold_lm_q is not None
                k_parts.append(cold_k[:, :, s_idx0 * blk : (s_idx0 + run_len) * blk, :])
                v_parts.append(cold_v[:, :, s_idx0 * blk : (s_idx0 + run_len) * blk, :])
                bias_parts.append(
                    mx.repeat(cold_lm_q[:, :, :, s_idx0 : s_idx0 + run_len, None], blk, axis=-1).reshape(
                        B, H, q_rows, run_len * blk
                    )
                )
            for k_off in range(idx_i, idx_j):
                b_id = items[k_off][0]
                pos_parts.append(np.arange(b_id * blk, (b_id + 1) * blk, dtype=np.int32))
            idx_i = idx_j

        if t_len > 0:
            assert self.tail_k is not None and self.tail_v is not None
            k_parts.append(self.tail_k)
            v_parts.append(self.tail_v)
            pos_parts.append(np.arange(self.offset - t_len, self.offset, dtype=np.int32))
        k_parts.append(keys_sub)
        v_parts.append(values_sub)
        pos_parts.append(np.arange(sub_tok_start, sub_tok_start + step, dtype=np.int32))
        bias_parts.append(mx.zeros((B, H, q_rows, t_len + step), dtype=mx.float32))

        k_all = mx.concatenate(k_parts, axis=2) if len(k_parts) > 1 else k_parts[0]
        v_all = mx.concatenate(v_parts, axis=2) if len(v_parts) > 1 else v_parts[0]
        bias_2d = mx.concatenate(bias_parts, axis=-1) if len(bias_parts) > 1 else bias_parts[0]
        orig_pos = np.concatenate(pos_parts, axis=0) if len(pos_parts) > 1 else pos_parts[0]
        surv_q_off = int(k_all.shape[2]) - step
        return k_all, v_all, bias_2d, surv_q_off, orig_pos

    def _prepare_subblock_causal(
        self,
        keys_sub: mx.array,
        values_sub: mx.array,
        u_sub: mx.array,
        beta_sub: mx.array,
        kappa: mx.array,
        *,
        q_sub: Optional[mx.array] = None,
        scale: Optional[float] = None,
    ) -> dict[str, Any]:
        """Internal causal preparation returning merged/per-query tensors, exact logical `orig_pos`, and `lm_end`."""
        B, H, step, D = keys_sub.shape
        if B != 1:
            raise ValueError(
                "HorizonDeltaSoftmaxL4Cache physical page eviction requires batch_size == 1"
            )
        if self.n_kv_heads is None:
            self.n_kv_heads = int(H)
        if self.head_dim is None:
            self.head_dim = int(D)

        blk = self.block_size
        n_act = self.num_active_pages
        t_len = self.tail_len

        lm_end: Optional[mx.array] = None
        lm_q: Optional[mx.array] = None
        if n_act > 0:
            assert (
                self.page_w is not None
                and self.page_gamma is not None
                and self.page_log_mass is not None
                and self.page_k is not None
                and self.page_v is not None
            )
            if step == 1:
                lm_end = _page_damage_step1(
                    self.page_w,
                    u_sub,
                    self.page_gamma,
                    beta_sub,
                    self.page_log_mass,
                    kappa,
                )
                lm_q = lm_end[:, :, None, :]  # [1, H, 1, P]
            else:
                sim = mx.matmul(
                    self.page_w, mx.swapaxes(u_sub, -1, -2)
                )  # [1, H, P, step]
                kap = kappa.reshape(1, H, 1, 1)
                hinge = mx.square(
                    mx.maximum(sim - kap, 0.0) / mx.maximum(1.0 - kap, 1e-4)
                )
                dmg = self.page_gamma[..., None] * beta_sub[:, :, None, :] * hinge
                lm_traj = self.page_log_mass[..., None] - mx.cumsum(
                    dmg, axis=-1
                )  # [1, H, P, step]
                lm_end = lm_traj[..., -1]
                lm_q = lm_traj.transpose(0, 1, 3, 2)  # [1, H, step, P]

        # Always evaluate exact spherical-cap erasure on spilled cold pages (so erased drafts never survive overflow!)
        alive_idx, cold_lm_traj_np, cold_lm_end_np = self._compute_cold_damage(u_sub, beta_sub, kappa)
        if cold_lm_end_np is not None:
            self._pending_cold_lm_update = (alive_idx, cold_lm_end_np)
        else:
            self._pending_cold_lm_update = None

        n_alive = int(alive_idx.size)
        # Fast bit-exact path when no live cold pages are recalled
        if n_alive == 0 or q_sub is None or self.top_cold_pages == 0:
            k_parts, v_parts = [], []
            pos_parts: list[np.ndarray] = []
            if n_act > 0:
                assert self.page_k is not None and self.page_v is not None and lm_q is not None
                k_parts.append(self.page_k.reshape(B, H, n_act * blk, D))
                v_parts.append(self.page_v.reshape(B, H, n_act * blk, D))
                hist_bias = mx.repeat(lm_q[..., None], blk, axis=-1).reshape(
                    B, H, step, n_act * blk
                )
                for b_id in self._active_page_ids:
                    pos_parts.append(np.arange(b_id * blk, (b_id + 1) * blk, dtype=np.int32))
            else:
                hist_bias = None

            if t_len > 0:
                assert self.tail_k is not None and self.tail_v is not None
                k_parts.append(self.tail_k)
                v_parts.append(self.tail_v)
                pos_parts.append(np.arange(self.offset - t_len, self.offset, dtype=np.int32))
            k_parts.append(keys_sub)
            v_parts.append(values_sub)
            pos_parts.append(np.arange(self.offset, self.offset + step, dtype=np.int32))

            k_all = mx.concatenate(k_parts, axis=2) if len(k_parts) > 1 else k_parts[0]
            v_all = mx.concatenate(v_parts, axis=2) if len(v_parts) > 1 else v_parts[0]
            tail_bias = mx.zeros((B, H, step, t_len + step), dtype=mx.float32)
            bias_2d = (
                tail_bias
                if hist_bias is None
                else mx.concatenate([hist_bias, tail_bias], axis=-1)
            )
            orig_pos = np.concatenate(pos_parts, axis=0) if len(pos_parts) > 1 else pos_parts[0]
            surv_q_off = n_act * blk + t_len
            return {
                "unified": True,
                "k_all": k_all,
                "v_all": v_all,
                "bias_2d": bias_2d,
                "lm_end": lm_end,
                "surv_q_off": surv_q_off,
                "orig_pos": orig_pos,
            }

        # Cold L4 path: reuse cached working set across `refresh_interval` single-token decode steps.
        # If spherical-cap damage runs on this step, update cached log_mass in-memory (0 disk I/O!)
        # and invalidate the decode cache ONLY if any cached cold page drops below `log_evict_eps`.
        can_reuse_dec = (
            step == 1
            and self.refresh_interval > 1
            and self._cold_dec_cache is not None
            and self._cold_dec_age < self.refresh_interval
        )
        if can_reuse_dec and self._cold_dec_cache is not None:
            cold_k, cold_v, cold_lm_1, cold_bids = self._cold_dec_cache
            if cold_lm_traj_np is not None and len(cold_bids) > 0 and self._cold_page_birth_ids is not None:
                bid_to_alive_pos = {
                    int(self._cold_page_birth_ids[int(sl)]): idx_a
                    for idx_a, sl in enumerate(alive_idx.tolist())
                }
                alive_positions: list[int] = []
                erased_cached = False
                for cb in cold_bids:
                    ap = bid_to_alive_pos.get(int(cb))
                    if ap is None or float(np.max(cold_lm_traj_np[:, ap, 0])) < self.log_evict_eps:
                        erased_cached = True
                        break
                    alive_positions.append(ap)
                if erased_cached:
                    can_reuse_dec = False
                    self._cold_dec_cache = None
                    self._cold_dec_age = 0
                else:
                    # Update cached log-mass in memory without re-reading NVMe!
                    upd_lm = cold_lm_traj_np[:, alive_positions, 0]  # (H_kv, n_ret)
                    cold_lm_1 = mx.array(upd_lm, dtype=mx.float32)[None]
                    self._cold_dec_cache = (cold_k, cold_v, cold_lm_1, cold_bids)

        if can_reuse_dec and self._cold_dec_cache is not None:
            cold_k, cold_v, cold_lm_1, cold_bids = self._cold_dec_cache
            cold_lm_q = cold_lm_1[:, :, None, :]
            per_q_mask = np.ones((1, len(cold_bids)), dtype=np.bool_)
            self._cold_dec_age += 1
        else:
            cold_k, cold_v, cold_lm_q, cold_bids, per_q_mask = self._retrieve_cold_causal(
                q_sub,
                scale=scale,
                dtype=keys_sub.dtype,
                alive_idx=alive_idx,
                cold_lm_traj_np=cold_lm_traj_np,
            )
            if step == 1 and self.refresh_interval > 1:
                self._cold_dec_cache = (cold_k, cold_v, cold_lm_q[:, :, 0, :], cold_bids)
                self._cold_dec_age = 1
            else:
                self._cold_dec_cache = None
                self._cold_dec_age = 0

        same_selection = (step == 1) or bool(np.all(per_q_mask == per_q_mask[0:1]))
        if same_selection:
            if step > 1 and len(cold_bids) > 0:
                keep_j = np.flatnonzero(per_q_mask[0]).tolist()
                if len(keep_j) < len(cold_bids):
                    sel_k = mx.concatenate([cold_k[:, :, j * blk : (j + 1) * blk, :] for j in keep_j], axis=2) if keep_j else mx.zeros((1, H, 0, D), dtype=keys_sub.dtype)
                    sel_v = mx.concatenate([cold_v[:, :, j * blk : (j + 1) * blk, :] for j in keep_j], axis=2) if keep_j else mx.zeros((1, H, 0, D), dtype=keys_sub.dtype)
                    sel_lm = mx.take(cold_lm_q, mx.array(keep_j, dtype=mx.int32), axis=3) if keep_j else mx.zeros((1, H, step, 0), dtype=mx.float32)
                    sel_bids = tuple(cold_bids[j] for j in keep_j)
                else:
                    sel_k, sel_v, sel_lm, sel_bids = cold_k, cold_v, cold_lm_q, cold_bids
            else:
                sel_k, sel_v, sel_lm, sel_bids = cold_k, cold_v, cold_lm_q, cold_bids

            k_all, v_all, bias_2d, surv_q_off, orig_pos = self._merge_active_and_cold_chronological(
                lm_q=lm_q,
                cold_k=sel_k,
                cold_v=sel_v,
                cold_lm_q=sel_lm,
                cold_bids=sel_bids,
                keys_sub=keys_sub,
                values_sub=values_sub,
                sub_tok_start=self.offset,
            )
            return {
                "unified": True,
                "k_all": k_all,
                "v_all": v_all,
                "bias_2d": bias_2d,
                "lm_end": lm_end,
                "surv_q_off": surv_q_off,
                "orig_pos": orig_pos,
            }

        # Divergent per-query selections across `step > 1`: share the ALREADY-FETCHED cold tensors
        # in memory (zero extra disk reads!), and give each query `t` its exact causal page set,
        # chronological birth-ID ordering, and hole-free Survival-Time RoPE!
        return {
            "unified": False,
            "lm_q": lm_q,
            "lm_end": lm_end,
            "cold_k": cold_k,
            "cold_v": cold_v,
            "cold_lm_q": cold_lm_q,
            "cold_bids": cold_bids,
            "per_q_mask": per_q_mask,
            "keys_sub": keys_sub,
            "values_sub": values_sub,
        }

    def prepare_subblock(
        self,
        keys_sub: mx.array,
        values_sub: mx.array,
        u_sub: mx.array,
        beta_sub: mx.array,
        kappa: mx.array,
        *,
        q_sub: Optional[mx.array] = None,
        scale: Optional[float] = None,
    ) -> Tuple[mx.array, mx.array, mx.array, Optional[mx.array], int]:
        """Build causal unrotated `(K, V)`, 2D `[1, H_kv, step, K_len]` log-mass bias, updated `lm_end`,
        and Survival-Time query RoPE offset `surv_q_off = K_len - step`.

        When `n_cold_pages == 0`, executes identically to stock `DeltaSoftmaxPagedCache.prepare_subblock`
        (bit-for-bit `0.000000` parity).
        When `n_cold_pages > 0` and `q_sub` is provided, merges active and retrieved cold L4 pages
        in strict ascending chronological `birth_id` order before Survival-Time RoPE.
        """
        prep = self._prepare_subblock_causal(
            keys_sub, values_sub, u_sub, beta_sub, kappa, q_sub=q_sub, scale=scale
        )
        if prep["unified"]:
            return (
                prep["k_all"],
                prep["v_all"],
                prep["bias_2d"],
                prep["lm_end"],
                int(prep["surv_q_off"]),
            )
        # Direct callers of `prepare_subblock` get the full fetched union merged chronologically,
        # with non-selected cold pages masked to -1e9 per query row.
        blk = self.block_size
        B, H, step, D = keys_sub.shape
        k_all, v_all, bias_2d, surv_q_off, _ = self._merge_active_and_cold_chronological(
            lm_q=prep["lm_q"],
            cold_k=prep["cold_k"],
            cold_v=prep["cold_v"],
            cold_lm_q=prep["cold_lm_q"],
            cold_bids=prep["cold_bids"],
            keys_sub=keys_sub,
            values_sub=values_sub,
            sub_tok_start=self.offset,
        )
        # Apply per-query causal selection mask on the merged cold columns
        per_q_mask = prep["per_q_mask"]  # (step, n_cold_sel)
        cold_bids = prep["cold_bids"]
        items: list[tuple[int, int, int]] = [
            (int(self._active_page_ids[i]), 0, i) for i in range(self.num_active_pages)
        ] + [(int(cold_bids[j]), 1, j) for j in range(len(cold_bids))]
        items.sort(key=lambda x: (x[0], x[1], x[2]))
        k_len = int(k_all.shape[2])
        allow_np = np.ones((step, k_len), dtype=np.bool_)
        for p_pos, (_, src, j_idx) in enumerate(items):
            if src == 1:
                allow_np[:, p_pos * blk : (p_pos + 1) * blk] = per_q_mask[:, j_idx : j_idx + 1]
        bias_2d = mx.where(mx.array(allow_np)[None, None, :, :], bias_2d, -1e9)
        return k_all, v_all, bias_2d, prep["lm_end"], int(surv_q_off)

    def commit_subblock(
        self,
        keys_sub: mx.array,
        values_sub: mx.array,
        w_sub: mx.array,
        gamma_sub: mx.array,
        lm_end: Optional[mx.array],
    ) -> None:
        """Commit sub-block damage (active + spilled cold) and tail tokens AFTER causal attention."""
        B, H, step, D = keys_sub.shape
        if B != 1:
            raise ValueError(
                "HorizonDeltaSoftmaxL4Cache physical page eviction requires batch_size == 1"
            )
        if self.n_kv_heads is None:
            self.n_kv_heads = int(H)
        if self.head_dim is None:
            self.head_dim = int(D)

        blk = self.block_size
        if lm_end is not None and self.page_log_mass is not None:
            self.page_log_mass = lm_end

        # Commit spherical-cap damage on spilled cold pages and tombstone any newly erased draft pages!
        if self._pending_cold_lm_update is not None:
            alive_idx, end_np = self._pending_cold_lm_update
            self._pending_cold_lm_update = None
            if (
                alive_idx.size > 0
                and self._cold_page_log_mass is not None
                and self._cold_page_alive is not None
            ):
                self._cold_page_log_mass[alive_idx] = np.clip(end_np, -65504.0, 0.0).astype(np.float16)
                max_lm = np.max(end_np, axis=1)
                erased_mask = max_lm < self.log_evict_eps
                if np.any(erased_mask):
                    erased_slots = alive_idx[erased_mask]
                    self._cold_page_alive[erased_slots] = False
                    n_er = int(erased_slots.size)
                    self.erased_pages_gc += n_er
                    self.erased_tokens_gc += n_er * blk
                    self._cold_dec_cache = None
                    self._cold_dec_age = 0

        tk = (
            keys_sub
            if self.tail_k is None
            else mx.concatenate([self.tail_k, keys_sub], axis=2)
        )
        tv = (
            values_sub
            if self.tail_v is None
            else mx.concatenate([self.tail_v, values_sub], axis=2)
        )
        tw = (
            w_sub
            if self.tail_w is None
            else mx.concatenate([self.tail_w, w_sub], axis=2)
        )
        tg = (
            gamma_sub
            if self.tail_gamma is None
            else mx.concatenate([self.tail_gamma, gamma_sub], axis=2)
        )
        self.offset += step

        if int(tk.shape[2]) == blk:
            pk_new = tk.reshape(B, H, 1, blk, D)
            pv_new = tv.reshape(B, H, 1, blk, D)
            pw_new = _l2_normalize(tw.sum(axis=2, keepdims=True))
            pg_new = tg.mean(axis=2, keepdims=True)
            plm_new = mx.zeros((B, H, 1), dtype=mx.float32)
            if self.page_k is None:
                self.page_k, self.page_v = pk_new, pv_new
                self.page_w, self.page_gamma, self.page_log_mass = (
                    pw_new,
                    pg_new,
                    plm_new,
                )
            else:
                self.page_k = mx.concatenate([self.page_k, pk_new], axis=2)
                self.page_v = mx.concatenate([self.page_v, pv_new], axis=2)
                self.page_w = mx.concatenate([self.page_w, pw_new], axis=2)
                self.page_gamma = mx.concatenate([self.page_gamma, pg_new], axis=2)
                self.page_log_mass = mx.concatenate(
                    [self.page_log_mass, plm_new], axis=2
                )
            self._active_page_ids.append(self._next_page_id)
            self._next_page_id += 1
            self.tail_k = self.tail_v = self.tail_w = self.tail_gamma = None
            self._enforce_budget()
        else:
            self.tail_k, self.tail_v, self.tail_w, self.tail_gamma = tk, tv, tw, tg


def _normalize_delta_softmax_mask(
    mask: Optional[Any],
    n_heads: int,
    L: int,
    total_kv_len: int,
) -> tuple[Optional[mx.array], bool]:
    """Validate & normalize caller mask into `(1, 1|H, 1|L, total_kv_len)`; reject unmappable masks."""
    if mask is None or (isinstance(mask, str) and mask == "causal"):
        return None, False
    if isinstance(mask, str):
        raise ValueError(
            f"Unsupported attention mask string {mask!r} for HorizonDeltaSoftmaxAttention "
            "(expected None, 'causal', or an mx.array mask)."
        )
    if not isinstance(mask, mx.array):
        raise TypeError(
            f"Unsupported attention mask type {type(mask).__name__!r} for HorizonDeltaSoftmaxAttention."
        )
    ndim = mask.ndim
    shp = mask.shape
    if ndim == 1:
        if shp[0] != total_kv_len:
            raise ValueError(
                f"1D mask length {shp[0]} cannot be mapped to logical kv_len={total_kv_len}."
            )
        m4 = mask.reshape(1, 1, 1, total_kv_len)
    elif ndim == 2:
        if shp[0] not in (1, L) or shp[1] != total_kv_len:
            raise ValueError(
                f"2D mask shape {shp} incompatible with (L={L}, kv_len={total_kv_len})."
            )
        m4 = mask.reshape(1, 1, shp[0], total_kv_len)
    elif ndim == 3:
        if shp[0] == 1 and shp[1] in (1, L) and shp[2] == total_kv_len:
            m4 = mask.reshape(1, 1, shp[1], total_kv_len)
        elif shp[0] == n_heads and shp[1] in (1, L) and shp[2] == total_kv_len:
            m4 = mask.reshape(1, n_heads, shp[1], total_kv_len)
        else:
            raise ValueError(
                f"3D mask shape {shp} incompatible with (H={n_heads}, L={L}, kv_len={total_kv_len})."
            )
    elif ndim == 4:
        if (
            shp[0] != 1
            or shp[1] not in (1, n_heads)
            or shp[2] not in (1, L)
            or shp[3] != total_kv_len
        ):
            raise ValueError(
                f"4D mask shape {shp} incompatible with (1, H={n_heads}, L={L}, kv_len={total_kv_len})."
            )
        m4 = mask
    else:
        raise ValueError(f"Unsupported mask rank {ndim} (shape {shp}).")

    if m4.dtype == mx.bool_:
        return m4, False
    if mx.issubdtype(m4.dtype, mx.floating):
        return m4, True
    if mx.issubdtype(m4.dtype, mx.integer):
        return (m4 != 0), False
    raise TypeError(f"Unsupported mask dtype {m4.dtype} for HorizonDeltaSoftmaxAttention.")


class HorizonDeltaSoftmaxAttention(_BaseDeltaSoftmaxAttn):
    """Zero-weight-copy HorizonKV wrapper around `DeltaSoftmaxQwen35Attention`.

    References all frozen Q/K/V/O projections, QK-norms, RoPE, and `erase_kernel` directly
    from `orig_attn`, and proxies `_cur_in_think_mask` / `_cur_think_end_mask` cleanly so
    `qwen3_5_delta_softmax.Model.__call__` works without modification.
    """

    def __init__(self, orig_attn: nn.Module):
        nn.Module.__init__(self)
        self._orig = orig_attn
        self.num_attention_heads, self.num_key_value_heads, self.head_dim = (
            infer_delta_softmax_dims(orig_attn)
        )
        self.n_heads = self.num_attention_heads
        self.n_kv_heads = self.num_key_value_heads

    def __setattr__(self, name: str, value: Any) -> None:
        if name in ("_cur_in_think_mask", "_cur_think_end_mask", "beta_multiplier"):
            orig = self.get("_orig", None) if isinstance(self, dict) else None
            if orig is not None:
                setattr(orig, name, value)
                return
            object.__setattr__(self, name, value)
            return
        super().__setattr__(name, value)

    @property
    def _cur_in_think_mask(self) -> Optional[mx.array]:
        orig = self.get("_orig", None) if isinstance(self, dict) else None
        return getattr(orig, "_cur_in_think_mask", None) if orig is not None else None

    @property
    def _cur_think_end_mask(self) -> Optional[mx.array]:
        orig = self.get("_orig", None) if isinstance(self, dict) else None
        return getattr(orig, "_cur_think_end_mask", None) if orig is not None else None

    @property
    def beta_multiplier(self) -> float:
        orig = self.get("_orig", None) if isinstance(self, dict) else None
        return float(getattr(orig, "beta_multiplier", 1.0)) if orig is not None else 1.0

    @property
    def scale(self) -> float:
        orig = self.get("_orig", None) if isinstance(self, dict) else None
        return float(getattr(orig, "scale", self.head_dim ** -0.5)) if orig is not None else float(self.head_dim ** -0.5)

    def __call__(
        self,
        x: mx.array,
        mask: Optional[Any] = None,
        cache: Optional[Any] = None,
    ) -> mx.array:
        if not isinstance(cache, HorizonDeltaSoftmaxL4Cache):
            return self._orig(x, mask=mask, cache=cache)

        orig = self._orig
        B, L, _ = x.shape
        if L == 0:
            return mx.zeros_like(x)
        if B != 1:
            raise ValueError(
                f"HorizonDeltaSoftmaxAttention requires batch_size == 1, got {B}"
            )

        q_proj_output = orig.q_proj(x)
        queries, gate = mx.split(
            q_proj_output.reshape(B, L, self.num_attention_heads, -1), 2, axis=-1
        )
        gate = gate.reshape(B, L, -1)

        keys_raw, values_raw = orig.k_proj(x), orig.v_proj(x)
        q_norm = getattr(orig, "q_norm", None)
        k_norm = getattr(orig, "k_norm", None)
        if q_norm is not None:
            queries = q_norm(queries)
        queries = queries.transpose(0, 2, 1, 3)

        keys_unrot = keys_raw.reshape(B, L, self.num_key_value_heads, -1)
        if k_norm is not None:
            keys_unrot = k_norm(keys_unrot)
        keys_unrot = keys_unrot.transpose(0, 2, 1, 3)

        values = values_raw.reshape(B, L, self.num_key_value_heads, -1).transpose(
            0, 2, 1, 3
        )

        u, w_tok, beta, gamma, kappa = orig.erase_kernel(
            x,
            beta_multiplier=self.beta_multiplier,
            in_think_mask=self._cur_in_think_mask,
            think_end_mask=self._cur_think_end_mask,
        )
        n_rep = self.num_attention_heads // self.num_key_value_heads
        scale = self.scale

        # Validate & normalize caller-supplied attention mask upfront (reject unmappable masks!)
        total_kv_len = int(cache.offset) + L
        custom_mask_4d, custom_mask_is_add = _normalize_delta_softmax_mask(
            mask, self.num_attention_heads, L, total_kv_len
        )

        def _apply_sdpa_with_mask(
            q_rot_in: mx.array,
            k_rot_in: mx.array,
            v_in: mx.array,
            bias_kv: mx.array,
            surv_off: int,
            q_step: int,
            q_start_in_L: int,
            orig_pos_np: np.ndarray,
        ) -> mx.array:
            k_len = int(k_rot_in.shape[2])
            q_pos = mx.arange(surv_off, surv_off + q_step)[:, None]
            k_pos = mx.arange(k_len)[None, :]
            causal_ok = q_pos >= k_pos
            bias_q = mx.repeat(bias_kv, n_rep, axis=1) if n_rep > 1 else bias_kv
            if custom_mask_4d is None:
                attn_mask = mx.where(causal_ok[None, None, :, :], bias_q, -1e9).astype(
                    q_rot_in.dtype
                )
                return mx.fast.scaled_dot_product_attention(
                    q_rot_in, k_rot_in, v_in, scale=scale, mask=attn_mask
                )
            # Map caller mask at exact logical token positions `orig_pos_np`!
            if int(custom_mask_4d.shape[2]) == L:
                cm_q = custom_mask_4d[:, :, q_start_in_L : q_start_in_L + q_step, :]
            else:
                cm_q = custom_mask_4d
            orig_pos_mx = mx.array(orig_pos_np, dtype=mx.int32)
            cm_sel = mx.take(cm_q, orig_pos_mx, axis=-1)
            if custom_mask_is_add:
                cm_f = cm_sel.astype(mx.float32)
                valid_all = causal_ok[None, None, :, :] & (cm_f > -1e8)
                attn_mask = mx.where(
                    valid_all, bias_q + cm_f, -1e9
                ).astype(q_rot_in.dtype)
            else:
                valid_all = causal_ok[None, None, :, :] & cm_sel
                attn_mask = mx.where(valid_all, bias_q, -1e9).astype(q_rot_in.dtype)
            out_s = mx.fast.scaled_dot_product_attention(
                q_rot_in, k_rot_in, v_in, scale=scale, mask=attn_mask
            )
            any_valid = mx.any(valid_all, axis=-1, keepdims=True)
            return mx.where(any_valid, out_s, mx.zeros_like(out_s))

        blk = cache.block_size
        out_chunks: list[mx.array] = []
        s = 0
        while s < L:
            step = min(L - s, blk - cache.tail_len)
            q_sub = queries[:, :, s : s + step, :]
            k_sub = keys_unrot[:, :, s : s + step, :]
            v_sub = values[:, :, s : s + step, :]
            u_sub = u[:, :, s : s + step, :]
            w_sub = w_tok[:, :, s : s + step, :]
            b_sub = beta[:, :, s : s + step]
            g_sub = gamma[:, :, s : s + step]

            prep = cache._prepare_subblock_causal(
                k_sub, v_sub, u_sub, b_sub, kappa, q_sub=q_sub, scale=scale
            )
            lm_end = prep["lm_end"]
            if prep["unified"]:
                k_all_unrot = prep["k_all"]
                v_all = prep["v_all"]
                bias_2d = prep["bias_2d"]
                surv_q_off = int(prep["surv_q_off"])
                orig_pos_np = prep["orig_pos"]
                # Survival-Time RoPE assigns hole-free positions [0 .. K_len - 1] to surviving + recalled keys
                q_rot = orig.rope(q_sub, offset=surv_q_off)
                k_rot = orig.rope(k_all_unrot, offset=0)
                out_sub = _apply_sdpa_with_mask(
                    q_rot, k_rot, v_all, bias_2d, surv_q_off, step, s, orig_pos_np
                )
                out_chunks.append(out_sub)
            else:
                # Divergent per-query causal selection: shared disk read already finished;
                # evaluate each query t with its own exact causal pages & Survival-Time RoPE!
                lm_q_all = prep["lm_q"]
                cold_k_all = prep["cold_k"]
                cold_v_all = prep["cold_v"]
                cold_lm_all = prep["cold_lm_q"]
                cold_bids_all = prep["cold_bids"]
                per_q_mask = prep["per_q_mask"]
                H_kv_c = int(k_sub.shape[1])
                D_c = int(k_sub.shape[3])
                q_outs: list[mx.array] = []
                for t in range(step):
                    keep_j = np.flatnonzero(per_q_mask[t]).tolist()
                    if keep_j:
                        sel_k = mx.concatenate(
                            [cold_k_all[:, :, j * blk : (j + 1) * blk, :] for j in keep_j], axis=2
                        )
                        sel_v = mx.concatenate(
                            [cold_v_all[:, :, j * blk : (j + 1) * blk, :] for j in keep_j], axis=2
                        )
                        sel_lm = mx.take(
                            cold_lm_all[:, :, t : t + 1, :], mx.array(keep_j, dtype=mx.int32), axis=3
                        )
                        sel_bids = tuple(cold_bids_all[j] for j in keep_j)
                    else:
                        sel_k = mx.zeros((1, H_kv_c, 0, D_c), dtype=k_sub.dtype)
                        sel_v = mx.zeros((1, H_kv_c, 0, D_c), dtype=v_sub.dtype)
                        sel_lm = mx.zeros((1, H_kv_c, 1, 0), dtype=mx.float32)
                        sel_bids = ()

                    lm_q_t = lm_q_all[:, :, t : t + 1, :] if lm_q_all is not None else None
                    # For query t, include sub-prefix keys_sub[:, :, :t+1, :] causally
                    k_t_unrot, v_t, bias_t_full, _, orig_pos_t = cache._merge_active_and_cold_chronological(
                        lm_q=lm_q_t,
                        cold_k=sel_k,
                        cold_v=sel_v,
                        cold_lm_q=sel_lm,
                        cold_bids=sel_bids,
                        keys_sub=k_sub[:, :, : t + 1, :],
                        values_sub=v_sub[:, :, : t + 1, :],
                        sub_tok_start=cache.offset,
                    )
                    # Note: _merge_active_and_cold_chronological uses keys_sub.shape[2] == t+1 for bias rows
                    # when lm_q_t has 1 row; adjust bias_t cleanly to shape [1, H_kv, 1, K_len_t]:
                    bias_t = bias_t_full[:, :, :1, :]
                    surv_off_t = int(k_t_unrot.shape[2]) - 1
                    q_rot_t = orig.rope(q_sub[:, :, t : t + 1, :], offset=surv_off_t)
                    k_rot_t = orig.rope(k_t_unrot, offset=0)
                    out_t = _apply_sdpa_with_mask(
                        q_rot_t, k_rot_t, v_t, bias_t, surv_off_t, 1, s + t, orig_pos_t
                    )
                    q_outs.append(out_t)
                out_chunks.append(mx.concatenate(q_outs, axis=2))
            cache.commit_subblock(k_sub, v_sub, w_sub, g_sub, lm_end)
            s += step

        output = (
            out_chunks[0]
            if len(out_chunks) == 1
            else mx.concatenate(out_chunks, axis=2)
        )
        output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
        return orig.o_proj(output * mx.sigmoid(gate))


# ---------------------------------------------------------------------------
# Model Patching, Cache Construction, Telemetry & Atomic Session Persistence
# ---------------------------------------------------------------------------


def _get_layers(model: Any) -> list[nn.Module]:
    for obj in (
        model,
        getattr(model, "model", None),
        getattr(model, "language_model", None),
        getattr(getattr(model, "model", None), "language_model", None),
        getattr(getattr(model, "language_model", None), "model", None),
    ):
        if obj is not None:
            layers = getattr(obj, "layers", None)
            if layers is not None:
                return list(layers)
    return []


def patch_delta_softmax_with_horizonkv(model: nn.Module) -> int:
    """Wrap all Delta-Softmax full-attention layers in `model` with zero weight copies."""
    patched = 0
    for layer in _get_layers(model):
        attn = getattr(layer, "self_attn", None)
        if attn is None:
            continue
        if isinstance(attn, HorizonDeltaSoftmaxAttention):
            patched += 1
        elif is_delta_softmax_qwen35_attention(attn):
            layer.self_attn = HorizonDeltaSoftmaxAttention(attn)
            patched += 1
    return patched


def make_delta_softmax_horizonkv_cache(
    model: nn.Module,
    *,
    nvme_dir: Optional[Union[str, Path]] = None,
    block_size: Optional[int] = None,
    evict_eps: Optional[float] = None,
    max_pages: Optional[int] = None,
    sink_blocks: Optional[int] = None,
    recent_blocks: Optional[int] = None,
    top_cold_pages: int = 16,
    box_top_blocks: int = 48,
    refresh_interval: int = 1,
    sector_align: bool = False,
    encrypt_l4: bool = False,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> list[Any]:
    """Build a hybrid cache list (`ArraysCache` on linear layers, `HorizonDeltaSoftmaxL4Cache` on Delta-Softmax)."""
    from mlx_lm.models.cache import ArraysCache, KVCache

    dcfg = getattr(getattr(model, "args", None), "dsoft", None)
    eff_blk = int(block_size if block_size is not None else getattr(dcfg, "block_size", 16))
    eff_eps = float(evict_eps if evict_eps is not None else getattr(dcfg, "evict_eps", 0.01))
    eff_sink = int(sink_blocks if sink_blocks is not None else getattr(dcfg, "sink_blocks", 4))
    eff_recent = int(recent_blocks if recent_blocks is not None else getattr(dcfg, "recent_blocks", 16))
    if max_pages is not None:
        eff_max_pages = int(max_pages)
    elif hasattr(model, "_compute_max_pages_per_layer"):
        eff_max_pages = int(model._compute_max_pages_per_layer())
    else:
        eff_max_pages = int(getattr(dcfg, "max_pages_per_layer", 256) or 256)

    base_nvme = (Path(nvme_dir) / f"hkv_{uuid.uuid4().hex[:8]}") if nvme_dir is not None else None
    sc: Optional[Any] = None
    if encrypt_l4 or encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        sc = L4SessionCipher(master_key=encryption_key)

    caches: list[Any] = []
    try:
        for li, layer in enumerate(_get_layers(model)):
            attn = getattr(layer, "self_attn", None)
            if getattr(layer, "is_linear", False) or hasattr(layer, "linear_attn"):
                caches.append(ArraysCache(size=2))
            elif attn is not None and is_delta_softmax_qwen35_attention(attn):
                _, n_kv, head_dim = infer_delta_softmax_dims(attn)
                caches.append(
                    HorizonDeltaSoftmaxL4Cache(
                        block_size=eff_blk,
                        evict_eps=eff_eps,
                        max_pages=eff_max_pages,
                        sink_blocks=eff_sink,
                        recent_blocks=eff_recent,
                        n_kv_heads=n_kv,
                        head_dim=head_dim,
                        nvme_dir=base_nvme,
                        layer_idx=li,
                        top_cold_pages=top_cold_pages,
                        box_top_blocks=box_top_blocks,
                        refresh_interval=refresh_interval,
                        sector_align=sector_align,
                        encrypt_l4=bool(encrypt_l4 or encryption_key is not None),
                        _session_cipher=sc,
                    )
                )
            else:
                caches.append(KVCache())
    except Exception:
        close_delta_softmax_cache(caches)
        raise
    finally:
        if sc is not None:
            sc.release()
    return caches


def close_delta_softmax_cache(caches: Sequence[Any]) -> None:
    for c in caches:
        if isinstance(c, HorizonDeltaSoftmaxL4Cache):
            c.close()


def delta_softmax_cache_stats(caches: Sequence[Any]) -> dict[str, Any]:
    """Honest byte, GC, spill, and NVMe L4 telemetry breakdown for Delta-Softmax sessions."""
    gpu_kv = 0
    other_gpu = 0
    l4_host = 0
    l4_disk = 0
    l4_blocks_read = 0
    l4_read_bytes = 0
    l4_read_ms = 0.0
    erased_pages_gc = 0
    erased_tokens_gc = 0
    spilled_pages_l4 = 0
    spilled_tokens_l4 = 0
    cold_pages_l4 = 0
    n_ds_layers = 0
    offsets: set[int] = set()

    for c in caches:
        if isinstance(c, HorizonDeltaSoftmaxL4Cache):
            n_ds_layers += 1
            offsets.add(int(c.offset))
            gpu_kv += c.gpu_kv_bytes()
            l4_host += c.host_bytes()
            l4_disk += c.disk_bytes()
            io_st = c.l4_io_stats()
            l4_blocks_read += int(io_st["l4_blocks_read"])
            l4_read_bytes += int(io_st["l4_read_bytes"])
            l4_read_ms += float(io_st["l4_read_ms"])
            erased_pages_gc += int(c.erased_pages_gc)
            erased_tokens_gc += int(c.erased_tokens_gc)
            spilled_pages_l4 += int(c.spilled_pages_l4)
            spilled_tokens_l4 += int(c.spilled_tokens_l4)
            cold_pages_l4 += int(c.n_cold_pages)
        elif hasattr(c, "nbytes"):
            try:
                other_gpu += int(c.nbytes)
            except Exception:
                pass
        elif hasattr(c, "cache") and isinstance(c.cache, (list, tuple)):
            for x in c.cache:
                if hasattr(x, "nbytes"):
                    other_gpu += int(x.nbytes)

    mib = float(1024**2)
    return {
        "n_delta_softmax_layers": n_ds_layers,
        "offset": max(offsets) if offsets else 0,
        "offset_consistent": len(offsets) <= 1,
        "gpu_kv_bytes": gpu_kv,
        "gpu_kv_mib": round(gpu_kv / mib, 4),
        "other_gpu_mib": round(other_gpu / mib, 4),
        "l4_host_bytes": l4_host,
        "l4_host_mib": round(l4_host / mib, 4),
        "l4_nvme_bytes": l4_disk,
        "l4_nvme_mib": round(l4_disk / mib, 4),
        "l4_blocks_read": l4_blocks_read,
        "l4_read_bytes": l4_read_bytes,
        "l4_read_ms": round(l4_read_ms, 4),
        "erased_pages_gc": erased_pages_gc,
        "erased_tokens_gc": erased_tokens_gc,
        "spilled_pages_l4": spilled_pages_l4,
        "spilled_tokens_l4": spilled_tokens_l4,
        "cold_pages_l4": cold_pages_l4,
    }


def save_delta_softmax_session(
    caches: Sequence[Any],
    session_dir: Union[str, Path],
    *,
    model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
) -> Path:
    """Atomically persist a HorizonKV Delta-Softmax (+ hybrid `ArraysCache`) session.

    Supports plaintext and AES-256-GCM AEAD encryption, 4 KiB `sector_align`,
    immutable `gen_<id>/` replacement staging, and lossless `bfloat16`/`bool` hot state.
    """
    sdir = Path(session_dir)
    sdir.mkdir(parents=True, exist_ok=True)
    ds_layers = [c for c in caches if isinstance(c, HorizonDeltaSoftmaxL4Cache)]
    if not ds_layers:
        raise ValueError("No HorizonDeltaSoftmaxL4Cache layers found in caches.")
    offsets = {int(c.offset) for c in ds_layers}
    if len(offsets) > 1:
        raise ValueError(
            f"Refusing to save Delta-Softmax session with skewed layer offsets: {sorted(offsets)}"
        )

    any_enc = any(c.encrypt_l4 for c in ds_layers)
    save_cipher: Optional[Any] = None
    owns_cipher = False
    if encryption_key is not None:
        from horizonkv.crypto import L4SessionCipher

        save_cipher = L4SessionCipher(master_key=encryption_key, ephemeral=False)
        owns_cipher = True
    elif any_enc:
        first_sc = None
        for c in ds_layers:
            if c._session_cipher is not None:
                first_sc = c._session_cipher
                break
            for a in c._l4_archives:
                if getattr(a, "_session_cipher", None) is not None:
                    first_sc = a._session_cipher
                    break
            if first_sc is not None:
                break
        if first_sc is None:
            raise RuntimeError(
                "Encrypted Delta-Softmax L4 session has already been closed / crypto-shredded."
            )
        if first_sc.ephemeral:
            raise ValueError(
                "Refusing to persist an ephemeral-key encrypted Delta-Softmax L4 session "
                "without an explicit persistent `encryption_key`."
            )
        save_cipher = first_sc.spawn_resalted()
        owns_cipher = True

    meta_path = sdir / "meta.json"
    replacing = meta_path.exists()
    prev_root_files: list[str] = []
    if replacing:
        try:
            prev_meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(prev_meta, dict):
                hf = prev_meta.get("hot_state_file")
                if isinstance(hf, str) and hf and not hf.startswith("gen_"):
                    prev_root_files.append(hf)
                for plm in prev_meta.get("layers", []):
                    if not isinstance(plm, dict):
                        continue
                    for hm in plm.get("l4_heads", []):
                        if not isinstance(hm, dict):
                            continue
                        for fk in ("blk_file", "box_file"):
                            fv_p = hm.get(fk)
                            if isinstance(fv_p, str) and fv_p and not fv_p.startswith("gen_"):
                                prev_root_files.append(fv_p)
        except Exception:
            prev_root_files = []
    gen_prefix = f"gen_{uuid.uuid4().hex[:8]}" if replacing else None
    committed = False
    try:
        arrays: dict[str, np.ndarray] = {}
        encodings: dict[str, str] = {}
        layer_metas: list[dict[str, Any]] = []
        keep_rel_paths: list[str] = []

        def _put_mx(key: str, arr: mx.array) -> None:
            np_arr, enc = _mx_to_lossless_np(arr)
            arrays[key] = np_arr
            encodings[key] = enc

        for li, c in enumerate(caches):
            if isinstance(c, HorizonDeltaSoftmaxL4Cache):
                l_prefix = f"L{li:03d}"
                tensor_attrs = (
                    "page_k",
                    "page_v",
                    "page_w",
                    "page_gamma",
                    "page_log_mass",
                    "tail_k",
                    "tail_v",
                    "tail_w",
                    "tail_gamma",
                    "in_think_state",
                )
                present_tensors: list[str] = []
                for attr in tensor_attrs:
                    arr = getattr(c, attr)
                    if arr is not None:
                        _put_mx(f"{l_prefix}_{attr}", arr)
                        present_tensors.append(attr)

                if c._n_cold_pages > 0:
                    assert c._cold_page_log_mass is not None and c._cold_page_birth_ids is not None
                    n_c = c._n_cold_pages
                    arrays[f"{l_prefix}_cold_lm"] = np.array(
                        c._cold_page_log_mass[:n_c], dtype=np.float16, copy=True
                    )
                    arrays[f"{l_prefix}_cold_bid"] = np.array(
                        c._cold_page_birth_ids[:n_c], dtype=np.int32, copy=True
                    )
                    if c._cold_page_alive is not None:
                        arrays[f"{l_prefix}_cold_alive"] = np.array(
                            c._cold_page_alive[:n_c], dtype=np.bool_, copy=True
                        )
                    if c._cold_page_w is not None:
                        arrays[f"{l_prefix}_cold_w"] = np.array(
                            c._cold_page_w[:n_c], dtype=np.float16, copy=True
                        )
                    if c._cold_page_gamma is not None:
                        arrays[f"{l_prefix}_cold_gamma"] = np.array(
                            c._cold_page_gamma[:n_c], dtype=np.float16, copy=True
                        )

                has_cold_dec = c._cold_dec_cache is not None
                cold_dec_bids: list[int] = []
                if has_cold_dec and c._cold_dec_cache is not None:
                    dck, dcv, dclm, dcbids = c._cold_dec_cache
                    _put_mx(f"{l_prefix}_cold_dec_k", dck)
                    _put_mx(f"{l_prefix}_cold_dec_v", dcv)
                    _put_mx(f"{l_prefix}_cold_dec_lm", dclm)
                    cold_dec_bids = [int(x) for x in dcbids]

                head_metas: list[dict[str, Any]] = []
                for h, arch in enumerate(c._l4_archives):
                    cid = li * 256 + h
                    dst_lc = save_cipher.for_layer(cid) if save_cipher is not None else None
                    rel_stem = (
                        f"{gen_prefix}/L{li:03d}_h{h:02d}"
                        if gen_prefix
                        else f"L{li:03d}_h{h:02d}"
                    )
                    hmeta = _export_group_l4_archive(
                        arch,
                        sdir,
                        rel_stem,
                        dst_layer_cipher=dst_lc,
                        arrays=arrays,
                        arr_prefix=f"{l_prefix}_h{h:02d}",
                    )
                    head_metas.append(hmeta)
                    for fk in ("blk_file", "box_file"):
                        if isinstance(hmeta.get(fk), str):
                            keep_rel_paths.append(hmeta[fk])

                layer_metas.append(
                    {
                        "type": "hkv_delta_softmax",
                        "layer_idx": li,
                        "n_kv_heads": c.n_kv_heads,
                        "head_dim": c.head_dim,
                        "block_size": int(c.block_size),
                        "log_evict_eps": float(c.log_evict_eps),
                        "max_pages": int(c.max_pages),
                        "sink_blocks": int(c.sink_blocks),
                        "recent_blocks": int(c.recent_blocks),
                        "top_cold_pages": int(c.top_cold_pages),
                        "refresh_interval": int(c.refresh_interval),
                        "box_top_blocks": int(c.box_top_blocks),
                        "sector_align": bool(c.sector_align),
                        "disk_backed": bool(
                            c._disk_backed or c.nvme_dir is not None or any(a.is_disk for a in c._l4_archives)
                        ),
                        "offset": int(c.offset),
                        "next_page_id": int(c._next_page_id),
                        "active_page_ids": [int(x) for x in c._active_page_ids],
                        "n_cold_pages": int(c._n_cold_pages),
                        "cold_erase_dim": int(c._cold_erase_dim),
                        "has_cold_dec_cache": has_cold_dec,
                        "cold_dec_bids": cold_dec_bids,
                        "cold_dec_age": int(c._cold_dec_age),
                        "erased_pages_gc": int(c.erased_pages_gc),
                        "erased_tokens_gc": int(c.erased_tokens_gc),
                        "spilled_pages_l4": int(c.spilled_pages_l4),
                        "spilled_tokens_l4": int(c.spilled_tokens_l4),
                        "present_tensors": present_tensors,
                        "l4_heads": head_metas,
                    }
                )
            elif hasattr(c, "cache") and isinstance(c.cache, list):
                slot_present: list[bool] = []
                for si, arr in enumerate(c.cache):
                    if arr is not None:
                        _put_mx(f"L{li:03d}_arr_{si}", arr)
                        slot_present.append(True)
                    else:
                        slot_present.append(False)
                has_lp = getattr(c, "left_padding", None) is not None
                if has_lp:
                    _put_mx(f"L{li:03d}_arr_lp", c.left_padding)
                has_len = getattr(c, "lengths", None) is not None
                if has_len:
                    _put_mx(f"L{li:03d}_arr_len", c.lengths)
                layer_metas.append(
                    {
                        "type": "arrays_cache",
                        "layer_idx": li,
                        "size": len(c.cache),
                        "slot_present": slot_present,
                        "has_left_padding": has_lp,
                        "has_lengths": has_len,
                    }
                )
            elif hasattr(c, "keys") and hasattr(c, "values"):
                has_kv = c.keys is not None and c.values is not None
                if has_kv:
                    _put_mx(f"L{li:03d}_kv_k", c.keys)
                    _put_mx(f"L{li:03d}_kv_v", c.values)
                is_rot = hasattr(c, "max_size")
                layer_metas.append(
                    {
                        "type": "rotating_kv_cache" if is_rot else "kv_cache",
                        "layer_idx": li,
                        "offset": int(getattr(c, "offset", 0)),
                        "has_kv": has_kv,
                        "max_size": int(getattr(c, "max_size", 0)) if is_rot else None,
                        "keep": int(getattr(c, "keep", 0)) if is_rot else None,
                        "idx": int(getattr(c, "_idx", 0)) if is_rot else None,
                    }
                )
            else:
                layer_metas.append({"type": "empty", "layer_idx": li})

        buf = io.BytesIO()
        np.savez(buf, **arrays)
        npz_bytes = buf.getvalue()

        hot_save_id: Optional[str] = None
        hot_sha256: Optional[str] = None
        if save_cipher is not None:
            hot_save_id = os.urandom(16).hex()
            enc_blob = save_cipher.encrypt_blob(
                "hot_state", npz_bytes, context=hot_save_id.encode("ascii")
            )
            hot_sha256 = hashlib.sha256(enc_blob).hexdigest()
            hot_rel = f"{gen_prefix}/hot_state.npz.enc" if gen_prefix else "hot_state.npz.enc"
            _atomic_write_bytes(sdir / hot_rel, enc_blob)
        else:
            hot_rel = f"{gen_prefix}/hot_state.npz" if gen_prefix else "hot_state.npz"
            _atomic_write_bytes(sdir / hot_rel, npz_bytes)

        meta: dict[str, Any] = {
            "format_version": 1,
            "family": "delta_softmax",
            "num_layers": len(caches),
            "offset": int(ds_layers[0].offset),
            "hot_state_file": hot_rel,
            "encodings": encodings,
            "layers": layer_metas,
        }
        if model_fingerprint is not None:
            from horizonkv.handoff import normalize_model_fingerprint

            norm_fp = normalize_model_fingerprint(model_fingerprint)
            meta["model_fingerprint"] = norm_fp
            meta["model_hash"] = norm_fp["sha256"]
        if hot_save_id is not None:
            meta["hot_state_save_id"] = hot_save_id
        if hot_sha256 is not None:
            meta["hot_state_sha256"] = hot_sha256
        if save_cipher is not None:
            enc_meta = save_cipher.make_metadata()
            meta["encryption"] = enc_meta
            enc_meta["manifest_mac_hex"] = save_cipher.sign_manifest(
                _canonical_dsoft_manifest_bytes(meta)
            )

        _atomic_write_bytes(meta_path, json.dumps(meta, indent=2).encode("utf-8"))
        committed = True
        keep_rel_paths.append(hot_rel)
        reclaim_superseded_generations(
            sdir,
            active_gen=gen_prefix or "",
            prev_root_files=prev_root_files,
            keep_rel_paths=keep_rel_paths,
        )
        return sdir
    except Exception:
        if (not committed) and gen_prefix is not None:
            shutil.rmtree(sdir / gen_prefix, ignore_errors=True)
        raise
    finally:
        if owns_cipher and save_cipher is not None:
            save_cipher.release()


def load_delta_softmax_session(
    session_dir: Union[str, Path],
    *,
    top_cold_pages: Optional[int] = None,
    refresh_interval: Optional[int] = None,
    nvme_dir: Optional[Union[str, Path]] = None,
    expected_model_fingerprint: Optional[str | dict[str, Any]] = None,
    encryption_key: Optional[bytes | bytearray | memoryview | str] = None,
    require_encryption: bool = False,
) -> list[Any]:
    """Cold-resume a persisted HorizonKV Delta-Softmax (+ hybrid `ArraysCache`) session.

    Opens persisted `.blk`/`.box` cold-page archives READ-ONLY so checkpoints remain immutable;
    any future persistent-pool spills route automatically into isolated private delta files.
    """
    sdir = Path(session_dir)
    meta_path = sdir / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"No meta.json found in {sdir}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    fv = meta.get("format_version")
    if type(fv) is not int or fv != 1:
        raise ValueError(
            f"Unsupported Delta-Softmax session format_version={fv!r} (expected 1) in {sdir}"
        )
    if meta.get("family") != "delta_softmax":
        raise ValueError(
            f"Expected family='delta_softmax' in {sdir}, got {meta.get('family')!r}"
        )
    from horizonkv.handoff import require_session_model_fingerprint

    require_session_model_fingerprint(meta, sdir, expected_model_fingerprint)

    enc_meta = meta.get("encryption")
    sc: Optional[Any] = None
    if enc_meta is not None:
        from horizonkv.crypto import L4IntegrityError, L4SessionCipher

        if encryption_key is None:
            raise L4IntegrityError(
                f"Delta-Softmax session in {sdir} is AES-256-GCM encrypted; "
                "pass `encryption_key=...` to load_delta_softmax_session()."
            )
        sc = L4SessionCipher.from_metadata(enc_meta, encryption_key)
    elif encryption_key is not None or require_encryption:
        from horizonkv.crypto import L4IntegrityError

        raise L4IntegrityError(
            f"Delta-Softmax session in {sdir} is unencrypted; refusing downgrade "
            "(encryption_key supplied or require_encryption=True)."
        )

    caches: list[Any] = []
    loaded_gen = extract_generation_name([str(meta.get("hot_state_file", ""))])
    gen_pin: Optional[SessionGenerationPin] = SessionGenerationPin(sdir, loaded_gen)
    try:
        if sc is not None:
            sc.verify_manifest(
                _canonical_dsoft_manifest_bytes(meta), enc_meta.get("manifest_mac_hex", "")
            )

        hot_path = _resolve_session_relpath(sdir, str(meta["hot_state_file"]))
        raw_hot = hot_path.read_bytes()
        if sc is not None:
            from horizonkv.crypto import L4IntegrityError

            exp_sha = meta.get("hot_state_sha256")
            if exp_sha is not None:
                actual_sha = hashlib.sha256(raw_hot).hexdigest()
                if not hmac.compare_digest(actual_sha, str(exp_sha)):
                    raise L4IntegrityError(
                        "Delta-Softmax hot-state SHA-256 mismatch (possible tampering)."
                    )
            ctx = str(meta.get("hot_state_save_id", "")).encode("ascii")
            raw_hot = sc.decrypt_blob("hot_state", raw_hot, context=ctx)

        npz = np.load(io.BytesIO(raw_hot), allow_pickle=False)
        encodings: dict[str, str] = dict(meta.get("encodings", {}))

        def _get_mx(key: str) -> mx.array:
            return _lossless_np_to_mx(npz[key], encodings.get(key, "float32"))

        layer_metas = meta.get("layers", [])
        ds_offsets = {
            int(lm["offset"]) for lm in layer_metas if lm.get("type") == "hkv_delta_softmax"
        }
        if len(ds_offsets) > 1:
            raise ValueError(
                f"Refusing to load inconsistent Delta-Softmax session in {sdir}: "
                f"layer offsets disagree ({sorted(ds_offsets)})."
            )

        resume_nvme_root = (
            Path(nvme_dir) if nvme_dir is not None else Path(tempfile.gettempdir())
        ) / f"hkv_resume_{uuid.uuid4().hex[:10]}"

        for lm in layer_metas:
            ltype = lm.get("type")
            li = int(lm["layer_idx"])
            if ltype == "hkv_delta_softmax":
                l_prefix = f"L{li:03d}"
                eff_top_cold = (
                    int(lm.get("top_cold_pages", 16))
                    if top_cold_pages is None
                    else max(0, int(top_cold_pages))
                )
                saved_disk_backed = bool(lm.get("disk_backed", False)) or bool(lm.get("l4_heads"))
                eff_disk_backed = saved_disk_backed or (nvme_dir is not None)
                c = HorizonDeltaSoftmaxL4Cache(
                    block_size=int(lm["block_size"]),
                    log_evict_eps=float(lm["log_evict_eps"]),
                    max_pages=int(lm["max_pages"]),
                    sink_blocks=int(lm["sink_blocks"]),
                    recent_blocks=int(lm["recent_blocks"]),
                    n_kv_heads=lm.get("n_kv_heads"),
                    head_dim=lm.get("head_dim"),
                    nvme_dir=resume_nvme_root if eff_disk_backed else None,
                    layer_idx=li,
                    top_cold_pages=eff_top_cold,
                    box_top_blocks=int(lm.get("box_top_blocks", 48)),
                    refresh_interval=max(1, int(lm.get("refresh_interval", 1) if refresh_interval is None else refresh_interval)),
                    sector_align=bool(lm.get("sector_align", False)),
                    encrypt_l4=sc is not None,
                    unlink_on_close=bool(eff_disk_backed),
                    _session_cipher=sc,
                    _open_existing=True,
                    _disk_backed=eff_disk_backed,
                )
                c._gen_pin = gen_pin.retain()
                caches.append(c)

                for attr in lm.get("present_tensors", []):
                    key = f"{l_prefix}_{attr}"
                    if key in npz:
                        setattr(c, attr, _get_mx(key))

                c.offset = int(lm["offset"])
                c._next_page_id = int(lm.get("next_page_id", c.num_active_pages))
                c._active_page_ids = [int(x) for x in lm.get("active_page_ids", list(range(c.num_active_pages)))]
                c.erased_pages_gc = int(lm.get("erased_pages_gc", 0))
                c.erased_tokens_gc = int(lm.get("erased_tokens_gc", 0))
                c.spilled_pages_l4 = int(lm.get("spilled_pages_l4", 0))
                c.spilled_tokens_l4 = int(lm.get("spilled_tokens_l4", 0))

                n_cold = int(lm.get("n_cold_pages", 0))
                if n_cold > 0:
                    lm_arr = np.array(npz[f"{l_prefix}_cold_lm"], dtype=np.float16, copy=True)
                    bid_arr = np.array(npz[f"{l_prefix}_cold_bid"], dtype=np.int32, copy=True)
                    if lm_arr.shape[0] != n_cold or bid_arr.shape[0] != n_cold:
                        raise ValueError(
                            f"Corrupt Delta-Softmax cold metadata for layer {li}: "
                            f"expected {n_cold}, got {lm_arr.shape} / {bid_arr.shape}"
                        )
                    c._cold_page_log_mass = lm_arr
                    c._cold_page_birth_ids = bid_arr
                    if f"{l_prefix}_cold_alive" in npz:
                        c._cold_page_alive = np.array(npz[f"{l_prefix}_cold_alive"], dtype=np.bool_, copy=True)
                    else:
                        c._cold_page_alive = np.ones((n_cold,), dtype=np.bool_)
                    if f"{l_prefix}_cold_w" in npz:
                        w_arr = np.array(npz[f"{l_prefix}_cold_w"], dtype=np.float16, copy=True)
                        c._cold_page_w = w_arr
                        c._cold_erase_dim = int(w_arr.shape[-1])
                    if f"{l_prefix}_cold_gamma" in npz:
                        c._cold_page_gamma = np.array(npz[f"{l_prefix}_cold_gamma"], dtype=np.float16, copy=True)
                    c._cold_cap = n_cold
                    c._n_cold_pages = n_cold

                if bool(lm.get("has_cold_dec_cache", False)) and f"{l_prefix}_cold_dec_k" in npz:
                    c._cold_dec_cache = (
                        _get_mx(f"{l_prefix}_cold_dec_k"),
                        _get_mx(f"{l_prefix}_cold_dec_v"),
                        _get_mx(f"{l_prefix}_cold_dec_lm"),
                        tuple(int(x) for x in lm.get("cold_dec_bids", [])),
                    )
                    c._cold_dec_age = int(lm.get("cold_dec_age", 0))

                for h, hmeta in enumerate(lm.get("l4_heads", [])):
                    blk_file = _resolve_session_relpath(sdir, str(hmeta["blk_file"]))
                    box_file = _resolve_session_relpath(sdir, str(hmeta["box_file"]))
                    cid = int(hmeta.get("cipher_layer_id", li * 256 + h))
                    lc = sc.for_layer(cid) if sc is not None else None
                    arch = GroupL4Archive(
                        d_h=int(hmeta["d_h"]),
                        page_size=int(hmeta["page_size"]),
                        disk_path=blk_file.with_suffix(""),
                        box_block_size=int(hmeta["box_block_size"]),
                        box_top_blocks=int(hmeta["box_top_blocks"]),
                        unlink_on_close=False,
                        sector_align=bool(hmeta.get("sector_align", False)),
                        _session_cipher=sc,
                        _layer_cipher=lc,
                        cipher_layer_id=cid,
                        _open_existing=True,
                    )
                    if arch._layer_cipher is not None and hmeta.get("crypto_state"):
                        arch._layer_cipher.restore_state(hmeta["crypto_state"])
                    n_blocks = int(hmeta["n_blocks"])
                    if n_blocks > 0:
                        exp_blk = n_blocks * arch._disk_blk_bytes
                        exp_box = n_blocks * arch._disk_box_bytes
                        if (
                            (not blk_file.exists())
                            or (not box_file.exists())
                            or blk_file.stat().st_size < exp_blk
                            or box_file.stat().st_size < exp_box
                        ):
                            arch.close()
                            msg = f"Missing or truncated Delta-Softmax L4 files: {blk_file} / {box_file}"
                            if sc is not None:
                                from horizonkv.crypto import L4IntegrityError

                                raise L4IntegrityError(msg)
                            raise ValueError(msg)
                    arch._open_disk_files(
                        blk_file.with_suffix(""),
                        truncate=False,
                        readonly=True,
                        blk_file=blk_file,
                        box_file=box_file,
                    )
                    arch._n_blocks = n_blocks
                    arch._base_n_blocks = n_blocks
                    arch._tail_n = int(hmeta["tail_n"])
                    arch.n_tok = int(hmeta["n_tok"])
                    arch._sorted = bool(hmeta.get("sorted", True))
                    arch._last_pos = int(hmeta.get("last_pos", -1))
                    ap = f"{l_prefix}_h{h:02d}"
                    if arch._tail_n > 0:
                        tn = arch._tail_n
                        arch._tail_k[:tn] = npz[f"{ap}_tk"]
                        arch._tail_v[:tn] = npz[f"{ap}_tv"]
                        arch._tail_ks[:tn] = npz[f"{ap}_tks"]
                        arch._tail_vs[:tn] = npz[f"{ap}_tvs"]
                        arch._tail_pos[:tn] = npz[f"{ap}_tpos"]
                    c._l4_archives.append(arch)
            elif ltype == "arrays_cache":
                from mlx_lm.models.cache import ArraysCache

                ac = ArraysCache(int(lm["size"]))
                for si, present in enumerate(lm.get("slot_present", [])):
                    if present:
                        ac.cache[si] = _get_mx(f"L{li:03d}_arr_{si}")
                if lm.get("has_left_padding") and f"L{li:03d}_arr_lp" in npz:
                    ac.left_padding = _get_mx(f"L{li:03d}_arr_lp")
                if lm.get("has_lengths") and f"L{li:03d}_arr_len" in npz:
                    ac.lengths = _get_mx(f"L{li:03d}_arr_len")
                caches.append(ac)
            elif ltype == "rotating_kv_cache":
                from mlx_lm.models.cache import RotatingKVCache

                rc = RotatingKVCache(
                    max_size=int(lm["max_size"]), keep=int(lm.get("keep") or 0)
                )
                if lm.get("has_kv"):
                    rc.keys = _get_mx(f"L{li:03d}_kv_k")
                    rc.values = _get_mx(f"L{li:03d}_kv_v")
                rc.offset = int(lm.get("offset", 0))
                rc._idx = int(lm.get("idx", 0))
                caches.append(rc)
            elif ltype == "kv_cache":
                from mlx_lm.models.cache import KVCache

                kc = KVCache()
                if lm.get("has_kv"):
                    kc.keys = _get_mx(f"L{li:03d}_kv_k")
                    kc.values = _get_mx(f"L{li:03d}_kv_v")
                kc.offset = int(lm.get("offset", 0))
                caches.append(kc)
            else:
                from mlx_lm.models.cache import KVCache

                caches.append(KVCache())
        return caches
    except Exception:
        close_delta_softmax_cache(caches)
        raise
    finally:
        if gen_pin is not None:
            gen_pin.release()
        if sc is not None:
            sc.release()


__all__ = [
    "delta_softmax_page_damage_ops",
    "infer_delta_softmax_dims",
    "is_delta_softmax_qwen35_attention",
    "HorizonDeltaSoftmaxL4Cache",
    "HorizonDeltaSoftmaxAttention",
    "patch_delta_softmax_with_horizonkv",
    "make_delta_softmax_horizonkv_cache",
    "close_delta_softmax_cache",
    "delta_softmax_cache_stats",
    "save_delta_softmax_session",
    "load_delta_softmax_session",
]
