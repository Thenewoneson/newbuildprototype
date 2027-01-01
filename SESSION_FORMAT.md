# HorizonKV binary session and radix cold-tier format specification

This document specifies HorizonKV's versioned on-disk formats and native C ABI for cross-engine prefill handoff (Issue `#27`) and radix cold-tier integration (Issue `#28`). All multi-byte integers and IEEE-754 floats are little-endian unless stated otherwise.

---

## 1. Canonical Versioning and `model_fingerprint`

Every HorizonKV session manifest carries a strict integer version and an optional canonical `model_fingerprint` object (`horizonkv/handoff.py`):

- Strict version checks: loaders and validators check `type(version) is int` (rejecting booleans, strings, floats, and unknown integers) before opening any hot-state or cold-archive payload file.
  - `torch_mla` (`session_meta.json`): `format_version = 1`
  - `qwen4` (`meta.json`): `version = 2` (and optional `format_version = 2`)
  - `mla` (`meta.json`): `version = 2`
  - `gqa` (`meta.json`): `format_version = 1`
  - `delta_softmax` (`meta.json`): `format_version = 1`
  - Radix cold tier (`.hkvnode`): `RADIX_FORMAT_VERSION = 1`
- **Canonical `model_fingerprint`:** `compute_model_fingerprint(model_or_spec)` computes a 32-byte SHA-256 digest over canonical sorted compact UTF-8 JSON (`separators=(",", ":")`) of the model specification (`model_type`, `architectures`, `num_hidden_layers`, `hidden_size`, `num_attention_heads`, `num_key_value_heads`, `head_dim`, `vocab_size`, `kv_lora_rank`, `qk_nope_head_dim`, `qk_rope_head_dim`, `v_head_dim`, `rope_theta`, quantization metadata, and optional checkpoint/tokenizer hashes). Stored in manifests as:
  ```json
  {
    "algorithm": "sha256",
    "version": 1,
    "sha256": "<64-char lowercase hex>",
    "spec": { "...": "..." }
  }
  ```
  `model_hash` duplicates the 64-char hex digest at top level. Any loader passed `expected_model_fingerprint` refuses a missing, tampered, or mismatched fingerprint by name before touching any payload file.
- Strict path containment: every relative file path in a manifest (`hot_state_file`, `state_file`, `blk_file`, `box_file`, `sbox_file`, `rel_disk_prefix`) must resolve strictly inside the session directory (no absolute paths, no `..` traversal, no symlink escape).
- Atomic generation replacement: savers write new generations into `gen_<uuid>/` subdirectories, `fsync` payloads, and atomically rename `meta.json` / `session_meta.json`. Unpinned superseded generations are reclaimed by `horizonkv/_gen_gc.py`.

---

## 2. Qwen4 session format (`family = "qwen4"`, `version = 2`)

Used by `save_qwen4_session()` / `load_qwen4_session()` in `palimpsest/mlx_x0/qwen4_hkv.py` for hybrid linear (`GatedDeltaNet`) + sparse full-attention (`QSAIndexer`) models such as `Qwen4-35B-A3B`.

### Directory layout

```text
<session_dir>/
  meta.json
  gen_<id>/
    state.npz               # (or state.npz.enc when encrypted) hot KV, partial tails, GatedDeltaNet ArraysCache
    L03.kv                  # packed int8 cold KV blocks
    L03.idx                 # fp16 compressed QSAIndexer block keys
    L03.sbox                # Level-2 super-box bounds (sbox_size = 64 blocks)
    ...
```

### Manifest (`meta.json`)

- `format`: `"horizonkv_qwen4_session"`
- `version`: `2`
- `state_file`: relative path to `state.npz` (or `state.npz.enc`)
- `state_sha256`: optional SHA-256 hex digest of `state_file`
- `model_fingerprint` / `model_hash`: optional canonical model fingerprint
- `encryption`: `null` or AES-256-GCM metadata object (Section 5)
- `layers`: list of `num_layers` entries in model order:
  - Linear layers: `{"type": "linear_arrays", "layer_idx": li, "n_slots": N, "slot_<i>_dtype": "..."}` (recurrent state stored inside `state.npz` under `L{li:02d}_s{slot}`)
  - Full-attention layers (`type == "hkv_full_attn"`):
    - `layer_idx`, `offset` (must be equal across all full-attention layers), `n_kv_heads`, `head_dim`, `idx_dim`, `compress_ratio` (`r`, typically `4`), `sbox_size` (typically `64`), `n_blocks`, `n_sboxes`, `rel_disk_prefix`, `hot_window`, `refresh_interval`, `refresh_phase`, `flush_phase`, `async_prefetch`, `exact_select`.

### Cold binary record layouts (per full-attention layer)

Let `G = n_kv_heads`, `r = compress_ratio`, `D = head_dim`, `Di = idx_dim`, `S = sbox_size`.

1. **`.kv` (`n_blocks` contiguous records)**
   Each plaintext record encodes one `r`-token block across `G` KV heads (`2*G*r*D + 4*G*r` bytes):
   - `k_i8`: `int8[G, r, D]` (`G * r * D` bytes), symmetric per-token quantized post-RoPE keys
   - `v_i8`: `int8[G, r, D]` (`G * r * D` bytes), symmetric per-token quantized values
   - `ks_f16`: `float16[G, r]` (`2 * G * r` bytes), per-token key scales `max(|k|)/127` clamped to `[tiny_fp16, 65504]`
   - `vs_f16`: `float16[G, r]` (`2 * G * r` bytes), per-token value scales `max(|v|)/127` clamped to `[tiny_fp16, 65504]`
   - Encrypted record size: plaintext size + `20` bytes (`4 B` big-endian write epoch + `16 B` GCM tag; the 12-byte nonce is derived deterministically from `(domain, record_idx, write_epoch)`).

2. **`.idx` (compressed QSAIndexer block keys)**
   - Plaintext (`n_blocks` records): `float16[Di]` (`2 * Di` bytes per block; `256 B` at `Di = 128`).
   - Encrypted (`n_sboxes` pages): grouped into `S`-block pages of `S * 2 * Di` plaintext bytes + `20` bytes AEAD overhead (`16,404 B` per page at `S = 64, Di = 128`).

3. **`.sbox` (`n_sboxes` records, covering `S` consecutive `.idx` blocks each)**
   Each plaintext record (`2 * Di + 4` bytes; `260 B` at `Di = 128`):
   - `bmin`: `int8[Di]` (`Di` bytes), outward-floored coordinate minimum (`floor(min_b / bscale)`)
   - `bmax`: `int8[Di]` (`Di` bytes), outward-ceiled coordinate maximum (`ceil(max_b / bscale)`)
   - `bscale`: `float16` (`2` bytes), outward-rounded scale `nextafter(max(|min|, |max|) / 127, +inf)`
   - `pad`: `uint16` (`2` bytes), zero-filled 4-byte alignment padding (`0`)
   - Encrypted record size: plaintext size + `20` bytes.

4. **Optional `.xq` exact-select per-key INT8 record (`exact_select=True`)**
   Each record is `Di + 4` bytes (`132 B` at `Di = 128`):
   - `codes`: `int8[Di]` (`Di` bytes)
   - `scale`: `float16` (`2` bytes)
   - `rho`: `float16` (`2` bytes), L2 quantization residual radius `||k - dequant(k)||_2` for certified `[L, U]` screening.

---

## 3. PyTorch / CUDA MLA session format (`family = "torch_mla"`, `format_version = 1`)

Used by `TorchHorizonMLACache.save_session()` and `TorchHorizonMLASession.save_session()` in `horizonkv/torch_mla.py` for absorbed MLA (`DeepSeek-V2`, `DeepSeek-V3`, `Kimi-K2`).

### Directory layout and manifest (`session_meta.json`)

```text
<session_dir>/
  session_meta.json
  gen_<id>/
    hot_state.pt            # (or hot_state.pt.enc) sink, hot window, tail, WHT centering means
    L00.mla.blk             # cold quantized (c_KV, k_pe, pos) blocks
    L00.mla.box             # Level-1 DC-Box bounds (1 per block)
    L00.mla.sbox            # Level-2 Super-Box bounds (1 per sbox_size blocks)
```

Let `d_c = kv_lora_rank`, `d_pe = qk_rope_head_dim`, `B = box_block_size` (default `16`), `S = sbox_size` (default `8`).

1. **`.mla.blk` (`n_blocks` records)**
   - `cold_quant = "int8"`: plaintext size `B * (d_c + d_pe + 8)` bytes per block (`c_i8: int8[B, d_c]`, `pe_i8: int8[B, d_pe]`, `cs_f16: f16[B]`, `pes_f16: f16[B]`, `pos_i32: int32[B]`).
   - `cold_quant = "wht4"` or `"wht3"`: plaintext size `B * (wht_any_record_bytes(d_c, bits) + wht_any_record_bytes(d_pe, bits) + 4)` bytes per block (chunked power-of-2 WHT packed codes + scales + `pos_i32`).
   - Encrypted record size: plaintext size + `20` bytes.

2. **`.mla.box` (`n_blocks` records) and `.mla.sbox` (`n_sboxes` records)**
   Each plaintext record is `2 * d_c + 2 * d_pe + 4` bytes:
   - `c_min: int8[d_c]`, `c_max: int8[d_c]`, `pe_min: int8[d_pe]`, `pe_max: int8[d_pe]`, `c_scale: float16`, `pe_scale: float16`.
   - Encrypted record size: plaintext size + `20` bytes.

---

## 4. Chained-key radix cold-tier format (`RADIX_FORMAT_VERSION = 1`, Issue `#28`)

Implemented identically in native Zig (`horizonkv/_native/hkv_radix.zig`) and Python (`horizonkv/radix.py`), with C99 bindings in [`horizonkv/_native/hkv_native.h`](horizonkv/_native/hkv_native.h).

### O(page) chained SHA-256 keys

- **Root key (32 bytes):**
  `root_key = SHA256("hkv-radix-v1\0" || le32(format_version) || le32(page_tokens) || model_fingerprint_32b || layer_schema_hash_32b)`
- **Child page key (32 bytes, O(page) cost):**
  `node_key = SHA256("hkv-radix-node-v1\0" || parent_key_32b || le32(n_tokens) || le32(token_id_0) ... le32(token_id_{n-1}))`

`page_tokens` is read per model family at open time (never hardcoded to 16). When `require_qsa_alignment=True`, `page_tokens % 4 == 0` is enforced for 4-token QSA pooling alignment.

### Immutable 160-byte `.hkvnode` binary header

| Byte Offset | Size | Type | Field | Constraints / Notes |
|---:|---:|---|---|---|
| `0..4` | `4` | `u8[4]` | `magic` | Exact ASCII `"HKVR"` |
| `4..8` | `4` | `u32_le` | `format_version` | Must equal `1` |
| `8..12` | `4` | `u32_le` | `page_tokens` | Must be `>= 1` |
| `12..16` | `4` | `u32_le` | `n_tokens` | Must satisfy `1 <= n_tokens <= page_tokens` |
| `16..20` | `4` | `u32_le` | `flags` | Bit 0: `HAS_INDEX`, Bit 1: `HAS_RECURRENT`, Bit 2: `ENCRYPTED` |
| `20..24` | `4` | `u32_le` | `depth_pages` | 1-based depth from root (`>= 1`) |
| `24..32` | `8` | `u64_le` | `prefix_tokens` | Total tokens from root through this node |
| `32..40` | `8` | `u64_le` | `kv_bytes` | Byte length of `kv_payload` |
| `40..48` | `8` | `u64_le` | `index_bytes` | Byte length of optional `.box`/`.xq` index payload |
| `48..56` | `8` | `u64_le` | `recurrent_bytes` | Byte length of optional cut-point recurrent SSM snapshot |
| `56..64` | `8` | `u64_le` | `reserved` | Must be `0` in v1 |
| `64..96` | `32` | `u8[32]` | `node_key` | 32-byte chained SHA-256 node key |
| `96..128` | `32` | `u8[32]` | `parent_key` | 32-byte parent key (`root_key` at depth 1) |
| `128..160` | `32` | `u8[32]` | `payload_sha256` | `SHA256(kv_payload || index_payload || recurrent_payload)` |

Immediately following byte `160` is the concatenated payload `kv_payload || index_payload || recurrent_payload` of exact length `kv_bytes + index_bytes + recurrent_bytes`.

### Native Zig and C99 linkage

- **Zig direct import (TensorFold `core/kv_prompts.zig` / `native/prompt_pages.zig`):** `@import("hkv_radix.zig")` exposes `computeRootKey`, `computeChainKey`, `chainPages`, `encodeHeader`, `verifyRecord`, and `scoreXqBounds`.
- **C / C++ / CUDA / Rust shared library:** Build `libhkv_native` with `zig build-lib -dynamic -OReleaseFast horizonkv/_native/hkv_native.zig` and `#include "hkv_native.h"` ([`horizonkv/_native/hkv_native.h`](horizonkv/_native/hkv_native.h)).

---

## 5. Optional AES-256-GCM AEAD framing

When `encrypt_l4=True` ([`SECURITY.md`](SECURITY.md)):
- A 256-bit master key derives per-session and per-layer subkeys via HKDF-SHA256 (`info = "hkv-l4-aead-v1"`).
- Each encrypted fixed-size record has layout `[write_epoch: 4B BE | ciphertext: plain_bytes | gcm_tag: 16B]` (`+20 B` overhead; the 12-byte GCM nonce is derived deterministically from `(domain, record_idx, write_epoch)`).
- AAD binds `(session_salt, layer_idx, domain, epoch, record_idx)` so blocks cannot be swapped across layers, files, epochs, or record indices.
- Manifest JSON carries an HMAC-SHA256 signature verified before reading payloads.

---

## 6. Validating and comparing handed-off sessions

Validate structure, version, `model_fingerprint`, schema, path containment, and exact payload byte sizes without loading tensors onto GPU:

```bash
hkv verify-handoff /path/to/foreign_session \
  --family qwen4 \
  --model-fingerprint sha256:<64-hex>
```

Compare a foreign-written session bit-for-bit against an HKV-written reference session for the same prompt (Issue `#27`):

```bash
hkv verify-handoff /path/to/foreign_session \
  --reference /path/to/hkv_reference_session
```

Python API (`horizonkv.validate_session_handoff` and `horizonkv.compare_session_handoff`):

```python
import horizonkv

report = horizonkv.compare_session_handoff(
    "/path/to/foreign_session",
    "/path/to/hkv_reference_session",
    expected_family="qwen4",
    expected_model_fingerprint=model,
)
assert report["exact_match"]
```

### Exporting Qwen4 v2 sessions from non-MLX engines (`Qwen4HandoffWriter`)

Python/PyTorch/CUDA/ROCm prefill engines without MLX installed can stream Qwen4 v2 sessions directly via `horizonkv.Qwen4HandoffWriter`:

```python
import horizonkv

with horizonkv.Qwen4HandoffWriter(
    "/path/to/foreign_session",
    num_layers=40,
    model_id="Qwen/Qwen4-35B-A3B",
    model_fingerprint=model_spec,
) as writer:
    writer.set_linear_layer_state(0, [conv_state, ssm_state])
    writer.configure_full_attn_layer(3, n_kv_heads=2, head_dim=256, idx_dim=128)
    writer.write_full_attn_layer_from_kv(3, k_post_rope, v_all, block_keys)
    writer.finalize()
```
