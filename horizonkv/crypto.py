"""HorizonKV L4 Authenticated Encryption (AES-256-GCM AEAD) & Instant Crypto-Shredding.

Addresses the four enterprise threat vectors for persistent NVMe L4 KV caches:
  1. Confidentiality (KV inversion / disk theft): Every cold NVMe record (`.kv`, `.idx`,
     `.sbox`, `.blk`, `.box`) and persisted hot state blob (`state.npz.enc` / `hot_state.pt.enc`)
     is encrypted with AES-256-GCM using hardware AES-NI / ARMv8 Crypto extensions via
     `cryptography` (OpenSSL/BoringSSL). Zero custom crypto primitives.
  2. Integrity (out-of-band cache poisoning & splicing): Every record carries a 128-bit GCM
     authentication tag with Associated Authenticated Data (AAD) binding
     `(session_salt, layer_idx, kind, record_idx, write_epoch)`. Any bit-flip, truncation,
     or block-swap across positions, layers, file kinds, or sessions fails closed with
     `L4IntegrityError` before touching GPU/CPU attention.
  3. Cross-Session / Cross-Tenant Isolation: Each session derives distinct per-`(layer, kind)`
     256-bit subkeys via HKDF-SHA256 from `(master_key, random_16B_session_salt)`.
  4. Lifecycle / SSD Wear-Leveling (Crypto-Shredding): Ephemeral sessions generate a random
     256-bit key in a mutable `bytearray` and overwrite it in place via `ctypes.memset` on
     `close()` / `shred()`, making all remaining NAND flash blocks permanently unreadable
     regardless of SSD wear-leveling. (Note: CPython/OpenSSL internal key schedules cannot
     guarantee physical DRAM erasure without OS `mlock`/enclave support; see `SECURITY.md`.)

Record wire format on disk (fixed-size random access, +20 bytes per record):
    [4-byte big-endian uint32 write_epoch | plain_rec_bytes ciphertext | 16-byte GCM tag]
    Nonce (96-bit, strictly unique per subkey): struct.pack(">IQ", write_epoch, record_idx)
"""

from __future__ import annotations

import base64
import ctypes
import hashlib
import hmac
import os
import re
import struct
import threading
from typing import Any, Optional

L4_ENCRYPTION_SCHEME = "aes-256-gcm-v1"
L4_HEADER_BYTES = 20  # 4-byte uint32 write_epoch + 16-byte GCM auth tag
L4_KEY_BYTES = 32     # 256-bit AES key
L4_SALT_BYTES = 16    # 128-bit per-session random salt
_KEY_CHECK_NONCE = b"\xff" * 12
_KEY_CHECK_AAD = b"horizonkv-l4-v1|key-check"
_BLOB_MAGIC = b"HKVE1\x00\x00\x00"  # 8-byte header for single-blob state files


class L4CryptoUnavailableError(ImportError):
    """Raised when encrypt_l4=True is requested without the optional `cryptography` package."""


class L4IntegrityError(ValueError):
    """Raised (fail-closed) on GCM authentication failure, tampering, swapping, or wrong key."""


class L4ShreddedError(RuntimeError):
    """Raised (fail-closed) when attempting to use an L4 cipher after crypto-shredding."""


def _import_aesgcm():
    try:
        from cryptography.exceptions import InvalidTag
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM
        return AESGCM, InvalidTag
    except ImportError as exc:
        raise L4CryptoUnavailableError(
            "HorizonKV L4 encryption requires the optional `cryptography` package "
            "(hardware AES-NI / ARMv8 AES-256-GCM). Install via: pip install 'horizonkv[crypto]' "
            "or: pip install cryptography"
        ) from exc


def _is_builtin_aesgcm_cls(cls: Any) -> bool:
    return (
        getattr(cls, "__name__", "") == "AESGCM"
        and getattr(cls, "__module__", "").startswith("cryptography.")
    )


def _zero_bytearray(buf: bytearray) -> None:
    """Best-effort in-place zeroization of a mutable bytearray via ctypes.memset."""
    n = len(buf)
    if n == 0:
        return
    try:
        raw = (ctypes.c_char * n).from_buffer(buf)
        ctypes.memset(ctypes.addressof(raw), 0, n)
    except Exception:
        for i in range(n):
            buf[i] = 0


def _hkdf_sha256(ikm: bytes | bytearray, salt: bytes, info: bytes, length: int = 32) -> bytearray:
    """RFC 5869 HKDF-SHA256 using stdlib hmac/hashlib (returns mutable bytearray for zeroization)."""
    prk = bytearray(hmac.new(salt, ikm, hashlib.sha256).digest())
    okm = bytearray()
    try:
        t = b""
        counter = 1
        while len(okm) < length:
            t = hmac.new(prk, t + info + bytes([counter]), hashlib.sha256).digest()
            okm.extend(t)
            counter += 1
        out = bytearray(okm[:length])
        return out
    finally:
        _zero_bytearray(okm)
        _zero_bytearray(prk)


_B64_STRICT_RE = re.compile(r"^[A-Za-z0-9+/_-]+={0,2}$")


def _strict_b64decode(s: str) -> bytes:
    """Decode standard or urlsafe base64 strictly (rejects non-base64 garbage characters)."""
    if not s or not _B64_STRICT_RE.match(s):
        raise ValueError("Invalid base64 characters in L4 encryption key.")
    norm = s.replace("-", "+").replace("_", "/")
    pad = (-len(norm)) % 4
    if pad == 3:
        raise ValueError("Invalid base64 length in L4 encryption key.")
    return base64.b64decode(norm + ("=" * pad), validate=True)


def generate_l4_key() -> bytearray:
    """Generate a cryptographically secure 256-bit (32-byte) L4 master key in a zeroizable bytearray."""
    return bytearray(os.urandom(L4_KEY_BYTES))


def normalize_l4_key(key: bytes | bytearray | memoryview | str) -> bytearray:
    """Validate and normalize a 32-byte L4 master key (raw bytes, 64-char hex, or strict base64)."""
    if isinstance(key, str):
        s = key.strip()
        if s.startswith("hex:"):
            raw = bytes.fromhex(s[4:])
        elif s.startswith("base64:") or s.startswith("b64:"):
            raw = _strict_b64decode(s.split(":", 1)[1])
        elif len(s) == 64:
            try:
                raw = bytes.fromhex(s)
            except ValueError:
                raw = _strict_b64decode(s)
        else:
            try:
                raw = _strict_b64decode(s)
            except Exception as exc:
                raise ValueError(
                    "Invalid L4 encryption key string: expected 32 raw bytes, 64 hex chars, or base64 encoding."
                ) from exc
    elif isinstance(key, (bytearray, memoryview)):
        raw_ba = bytearray(key)
        if len(raw_ba) != L4_KEY_BYTES:
            _zero_bytearray(raw_ba)
            raise ValueError(
                f"HorizonKV AES-256-GCM requires an exact {L4_KEY_BYTES}-byte (256-bit) key, got {len(raw_ba)} bytes."
            )
        return raw_ba
    elif isinstance(key, bytes):
        raw = key
    else:
        raise TypeError(f"Expected bytes, bytearray, or str for encryption_key, got {type(key).__name__}")

    if len(raw) != L4_KEY_BYTES:
        raise ValueError(
            f"HorizonKV AES-256-GCM requires an exact {L4_KEY_BYTES}-byte (256-bit) key, got {len(raw)} bytes."
        )
    return bytearray(raw)


def key_from_env(var_name: str = "HKV_L4_KEY") -> bytearray:
    """Load and validate a 256-bit L4 key from an environment variable (hex or base64)."""
    val = os.environ.get(var_name, "").strip()
    if not val:
        raise ValueError(f"Environment variable {var_name!r} is not set or empty.")
    return normalize_l4_key(val)


class L4SessionCipher:
    """Per-session AES-256-GCM key hierarchy with reference-counted lifecycle and crypto-shredding.

    - Ephemeral mode (`ephemeral=True`, default when no `master_key` is passed):
      Generates a fresh 256-bit CSPRNG master key and 16-byte `session_salt`. Calling
      `save_session()` without an explicit persistent key fails closed (`ValueError`).
    - Persistent mode (`master_key` supplied):
      Uses the caller's 32-byte key + random 16-byte `session_salt` so saved sessions can
      be cold-resumed after restart without ever writing the key to disk.
    """

    def __init__(
        self,
        master_key: Optional[bytes | bytearray | memoryview | str] = None,
        *,
        session_salt: Optional[bytes] = None,
        ephemeral: Optional[bool] = None,
    ) -> None:
        self._aesgcm_cls, self._invalid_tag_cls = _import_aesgcm()
        if master_key is None:
            self._master_key = generate_l4_key()
            self.ephemeral = True if ephemeral is None else bool(ephemeral)
        else:
            self._master_key = normalize_l4_key(master_key)
            self.ephemeral = False if ephemeral is None else bool(ephemeral)

        if session_salt is None:
            self.session_salt: bytes = os.urandom(L4_SALT_BYTES)
        else:
            salt_b = bytes(session_salt)
            if len(salt_b) != L4_SALT_BYTES:
                _zero_bytearray(self._master_key)
                raise ValueError(f"session_salt must be {L4_SALT_BYTES} bytes, got {len(salt_b)}")
            self.session_salt = salt_b

        self._lock = threading.RLock()
        self._shredded = False
        self._refcount = 1
        self._subkeys: dict[tuple[int, str], tuple[bytearray, Any]] = {}
        self._layer_ciphers: dict[int, L4LayerCipher] = {}
        self._key_check_hex: Optional[str] = None
        self._use_native_aead = False
        if _is_builtin_aesgcm_cls(self._aesgcm_cls):
            try:
                from horizonkv.native import native_aead_available

                self._use_native_aead = bool(native_aead_available())
            except Exception:
                self._use_native_aead = False

    @property
    def is_shredded(self) -> bool:
        return self._shredded

    def retain(self) -> "L4SessionCipher":
        """Increment reference count (used by lightweight snapshot() forks sharing O_RDONLY FDs)."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("Cannot retain a crypto-shredded L4SessionCipher.")
            self._refcount += 1
            return self

    def release(self) -> None:
        """Decrement reference count; crypto-shred immediately when the last owner closes."""
        with self._lock:
            if self._shredded:
                return
            self._refcount -= 1
            if self._refcount <= 0:
                self._shred_locked()

    def shred(self) -> None:
        """Immediately zeroize the master key and all derived subkeys in RAM (fail-closed)."""
        with self._lock:
            self._shred_locked()

    def _shred_locked(self) -> None:
        if self._shredded:
            return
        self._shredded = True
        self._refcount = 0
        _zero_bytearray(self._master_key)
        for sub_buf, _aead in self._subkeys.values():
            _zero_bytearray(sub_buf)
        self._subkeys.clear()
        self._layer_ciphers.clear()

    def __del__(self) -> None:
        try:
            self.shred()
        except Exception:
            pass

    def _get_subkey_bytes(self, layer_idx: int, kind: str) -> bytearray:
        """Derive/cache raw 32-byte subkey (must be called under `self._lock` for HMAC use)."""
        key_id = (int(layer_idx), str(kind))
        entry = self._subkeys.get(key_id)
        if entry is not None:
            return entry[0]
        info = b"horizonkv-l4-v1|" + struct.pack(">i", int(layer_idx)) + b"|" + kind.encode("ascii")
        sub_buf = _hkdf_sha256(self._master_key, self.session_salt, info, length=L4_KEY_BYTES)
        self._subkeys[key_id] = (sub_buf, None)
        return sub_buf

    def _copy_subkey_for_native(self, layer_idx: int, kind: str) -> bytearray:
        """Return a short-lived zeroizable copy of the 32-byte subkey under lock for native Zig AEAD."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            return bytearray(self._get_subkey_bytes(layer_idx, kind))

    def _get_aead(self, layer_idx: int, kind: str) -> Any:
        key_id = (int(layer_idx), str(kind))
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            entry = self._subkeys.get(key_id)
            if entry is not None and entry[1] is not None:
                return entry[1]
            if entry is not None:
                sub_buf = entry[0]
            else:
                info = b"horizonkv-l4-v1|" + struct.pack(">i", int(layer_idx)) + b"|" + kind.encode("ascii")
                sub_buf = _hkdf_sha256(self._master_key, self.session_salt, info, length=L4_KEY_BYTES)
            aead = self._aesgcm_cls(bytes(sub_buf))
            self._subkeys[key_id] = (sub_buf, aead)
            return aead

    def spawn_resalted(self) -> "L4SessionCipher":
        """Create a new persistent cipher sharing this master key with a fresh 128-bit random salt."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            if self.ephemeral:
                raise ValueError(
                    "Refusing to persist an ephemeral-key encrypted L4 session without an explicit "
                    "persistent `encryption_key` (ephemeral keys are crypto-shredded on close())."
                )
            return L4SessionCipher(master_key=self._master_key, ephemeral=False)

    def spawn_fork(self) -> "L4SessionCipher":
        """Create an independent cipher for a writable fork/clone with a fresh random salt (zero nonce reuse).

        Persistent sessions keep their master key (with a fresh salt) so the fork can still be saved;
        ephemeral sessions get an independent random ephemeral key so crypto-shredding stays isolated.
        """
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            if self.ephemeral:
                return L4SessionCipher(master_key=None, ephemeral=True)
            return L4SessionCipher(master_key=self._master_key, ephemeral=False)

    def sign_manifest(self, canonical_payload: bytes) -> str:
        """Compute an HMAC-SHA256 tag over canonical session manifest JSON (anti-tamper & anti-rollback)."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            sub = self._get_subkey_bytes(-1, "manifest")
            mac = hmac.new(
                sub, b"horizonkv-l4-v1|manifest|" + self.session_salt + b"|" + canonical_payload, hashlib.sha256
            )
            return mac.hexdigest()

    def verify_manifest(self, canonical_payload: bytes, mac_hex: str) -> None:
        """Verify session manifest HMAC-SHA256 tag fail-closed with constant-time comparison."""
        expected = self.sign_manifest(canonical_payload)
        if not isinstance(mac_hex, str) or not hmac.compare_digest(expected, mac_hex):
            raise L4IntegrityError(
                "L4 session manifest MAC verification failed (possible metadata tampering or rollback)."
            )

    def for_layer(self, layer_idx: int) -> "L4LayerCipher":
        li = int(layer_idx)
        if li < 0:
            raise ValueError(f"layer_idx must be >= 0 (negative indices are reserved), got {li}")
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            lc = self._layer_ciphers.get(li)
            if lc is None:
                lc = L4LayerCipher(self, li)
                self._layer_ciphers[li] = lc
            return lc

    def make_metadata(self) -> dict[str, Any]:
        """Return public JSON-serializable encryption metadata (salt + key-check tag; NEVER the key!)."""
        with self._lock:
            if self._shredded:
                raise L4ShreddedError("L4SessionCipher has been crypto-shredded.")
            if self._key_check_hex is None:
                aead = self._get_aead(-1, "keycheck")
                # Encrypt empty payload once per session under dedicated keycheck subkey + fixed nonce
                tag = aead.encrypt(_KEY_CHECK_NONCE, b"", _KEY_CHECK_AAD + b"|" + self.session_salt)
                self._key_check_hex = tag.hex()
            kc_hex = self._key_check_hex
        return {
            "scheme": L4_ENCRYPTION_SCHEME,
            "session_salt_hex": self.session_salt.hex(),
            "key_check_hex": kc_hex,
            "header_bytes": L4_HEADER_BYTES,
        }

    @classmethod
    def from_metadata(
        cls,
        enc_meta: dict[str, Any],
        master_key: bytes | bytearray | memoryview | str,
    ) -> "L4SessionCipher":
        """Reconstruct a session cipher from persisted metadata and verify `key_check_hex` fail-closed."""
        if not isinstance(enc_meta, dict):
            raise L4IntegrityError(f"Corrupt encryption metadata (expected dict, got {type(enc_meta).__name__}).")
        scheme = enc_meta.get("scheme")
        if scheme != L4_ENCRYPTION_SCHEME:
            raise L4IntegrityError(f"Unsupported L4 encryption scheme: {scheme!r} (expected {L4_ENCRYPTION_SCHEME!r})")
        hb = enc_meta.get("header_bytes")
        if hb is not None and int(hb) != L4_HEADER_BYTES:
            raise L4IntegrityError(f"Unsupported L4 header_bytes {hb!r} (expected {L4_HEADER_BYTES}).")
        try:
            salt = bytes.fromhex(str(enc_meta["session_salt_hex"]))
            key_check = bytes.fromhex(str(enc_meta["key_check_hex"]))
        except Exception as exc:
            raise L4IntegrityError(f"Corrupt encryption metadata in session manifest: {exc}") from exc
        if len(salt) != L4_SALT_BYTES:
            raise L4IntegrityError(
                f"Corrupt L4 session_salt length {len(salt)} (expected {L4_SALT_BYTES})."
            )

        cipher = cls(master_key=master_key, session_salt=salt, ephemeral=False)
        try:
            aead = cipher._get_aead(-1, "keycheck")
            pt = aead.decrypt(_KEY_CHECK_NONCE, key_check, _KEY_CHECK_AAD + b"|" + salt)
            if pt != b"":
                raise L4IntegrityError("Corrupt L4 key_check payload in session manifest.")
        except cipher._invalid_tag_cls as exc:
            cipher.shred()
            raise L4IntegrityError(
                "L4 session key verification failed (wrong encryption key or tampered meta.json)."
            ) from exc
        except Exception:
            cipher.shred()
            raise
        return cipher

    def encrypt_blob(self, kind: str, plaintext: bytes, *, context: bytes = b"") -> bytes:
        """Encrypt a single persisted state blob (e.g., `state.npz` or `hot_state.pt`) with a fresh random nonce."""
        aead = self._get_aead(-1, f"blob:{kind}")
        nonce = os.urandom(12)
        aad = b"horizonkv-l4-v1|blob|" + self.session_salt + b"|" + kind.encode("ascii")
        if context:
            aad += b"|" + bytes(context)
        ct_and_tag = aead.encrypt(nonce, plaintext, aad)
        return _BLOB_MAGIC + nonce + ct_and_tag

    def decrypt_blob(self, kind: str, blob: bytes, *, context: bytes = b"") -> bytes:
        """Decrypt and authenticate a persisted state blob; fails closed with `L4IntegrityError`."""
        if len(blob) < len(_BLOB_MAGIC) + 12 + 16 or blob[: len(_BLOB_MAGIC)] != _BLOB_MAGIC:
            raise L4IntegrityError(f"Corrupt or unencrypted L4 state blob for {kind!r}.")
        aead = self._get_aead(-1, f"blob:{kind}")
        nonce = blob[len(_BLOB_MAGIC) : len(_BLOB_MAGIC) + 12]
        ct_and_tag = blob[len(_BLOB_MAGIC) + 12 :]
        aad = b"horizonkv-l4-v1|blob|" + self.session_salt + b"|" + kind.encode("ascii")
        if context:
            aad += b"|" + bytes(context)
        try:
            return aead.decrypt(nonce, ct_and_tag, aad)
        except self._invalid_tag_cls as exc:
            raise L4IntegrityError(
                f"AES-256-GCM authentication failed on L4 state blob {kind!r} (tampered or wrong key)."
            ) from exc


class L4LayerCipher:
    """Per-layer fixed-record AES-256-GCM AEAD codec with monotonic epoch nonce protection.

    Every record `i` in file `kind` (e.g. `"kv"`, `"idx"`, `"idx_page"`, `"sbox"`, `"blk"`, `"box"`) is stored
    at exact byte offset `i * (plain_rec_bytes + 20)` as:
        `[4B big-endian write_epoch | plain_rec_bytes ciphertext | 16B GCM tag]`
    """

    def __init__(self, session: L4SessionCipher, layer_idx: int) -> None:
        self.session = session
        self.layer_idx = int(layer_idx)
        self._lock = threading.Lock()
        self._epochs: dict[str, int] = {}
        self._epoch_floors: dict[str, list[tuple[int, int]]] = {}
        self._seen_kinds: set[str] = set()
        self._aad_prefix_cache: dict[str, bytes] = {}
        self._layer_be = struct.pack(">i", self.layer_idx)

    @property
    def is_shredded(self) -> bool:
        return self.session.is_shredded

    def disk_record_bytes(self, plain_rec_bytes: int) -> int:
        return int(plain_rec_bytes) + L4_HEADER_BYTES

    def bump_epoch(self, kind: Optional[str] = None, *, from_idx: int = 0) -> None:
        """Increment monotonic write_epoch after truncate() so rewritten indices never reuse a nonce or allow rollback."""
        from_i = int(from_idx)
        if from_i < 0:
            raise ValueError(f"from_idx must be >= 0, got {from_i}")
        with self._lock:
            if kind is not None:
                keys = [kind]
            else:
                known = self._seen_kinds | set(self._epochs.keys())
                keys = sorted(known) if known else ["kv", "idx", "idx_page", "sbox", "blk", "box"]
            for k in keys:
                self._seen_kinds.add(k)
                nxt = self._epochs.get(k, 0) + 1
                if nxt >= (1 << 32):
                    raise OverflowError(f"L4 write_epoch exhausted for {k!r} (2^32 truncations on one session).")
                self._epochs[k] = nxt
                floors = self._epoch_floors.setdefault(k, [])
                # Compact redundant floors >= from_idx
                floors[:] = [(idx, ep) for idx, ep in floors if idx < from_i]
                floors.append((from_i, nxt))

    def _get_epoch_bounds(self, kind: str) -> tuple[int, list[tuple[int, int]]]:
        with self._lock:
            return self._epochs.get(kind, 0), list(self._epoch_floors.get(kind, ()))

    @staticmethod
    def _check_epoch(rec_id: int, epoch: int, max_epoch: int, floors: list[tuple[int, int]], layer_idx: int, kind: str) -> None:
        if epoch > max_epoch:
            raise L4IntegrityError(
                f"Invalid future write_epoch {epoch} > {max_epoch} on layer {layer_idx} {kind!r} record {rec_id}."
            )
        if floors:
            min_ep = 0
            for cut_idx, ep in floors:
                if rec_id >= cut_idx and ep > min_ep:
                    min_ep = ep
            if epoch < min_ep:
                raise L4IntegrityError(
                    f"Rollback/replay detected (epoch {epoch} < min {min_ep}) on layer {layer_idx} {kind!r} record {rec_id}."
                )

    def _get_epoch(self, kind: str) -> int:
        with self._lock:
            self._seen_kinds.add(kind)
            return self._epochs.get(kind, 0)

    def export_state(self) -> dict[str, Any]:
        """Export per-kind write epochs and anti-rollback floors for authenticated manifest persistence."""
        with self._lock:
            return {
                "epochs": {str(k): int(v) for k, v in self._epochs.items()},
                "epoch_floors": {
                    str(k): [[int(idx), int(ep)] for idx, ep in floors]
                    for k, floors in self._epoch_floors.items()
                },
            }

    def restore_state(self, state: Optional[dict[str, Any]]) -> None:
        """Restore per-kind write epochs and anti-rollback floors from an authenticated session manifest."""
        if not state:
            return
        with self._lock:
            raw_epochs = state.get("epochs", {})
            raw_floors = state.get("epoch_floors", {})
            for k, v in raw_epochs.items():
                ep = int(v)
                if ep < 0 or ep >= (1 << 32):
                    raise L4IntegrityError(f"Invalid persisted write_epoch {ep} for {k!r}.")
                self._epochs[str(k)] = ep
            for k, flist in raw_floors.items():
                parsed: list[tuple[int, int]] = []
                for pair in flist:
                    if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                        raise L4IntegrityError(f"Corrupt persisted epoch_floors for {k!r}.")
                    idx, ep = int(pair[0]), int(pair[1])
                    if idx < 0 or ep < 0 or ep >= (1 << 32):
                        raise L4IntegrityError(f"Invalid persisted epoch floor ({idx}, {ep}) for {k!r}.")
                    parsed.append((idx, ep))
                self._epoch_floors[str(k)] = parsed

    def _aad_prefix(self, kind: str) -> bytes:
        with self._lock:
            p = self._aad_prefix_cache.get(kind)
            if p is None:
                p = b"hkv-l4-v1|" + self.session.session_salt + self._layer_be + kind.encode("ascii") + b"|"
                self._aad_prefix_cache[kind] = p
            return p

    def encrypt_records(
        self,
        kind: str,
        start_idx: int,
        plain_bytes: bytes | memoryview,
        plain_rec_bytes: int,
    ) -> bytes:
        """Encrypt `cnt` contiguous fixed-size records starting at `start_idx`."""
        n_bytes = len(plain_bytes)
        if n_bytes == 0:
            return b""
        if start_idx < 0:
            raise ValueError(f"start_idx must be >= 0, got {start_idx}")
        if n_bytes % plain_rec_bytes != 0:
            raise ValueError(f"Plaintext byte length {n_bytes} is not a multiple of record size {plain_rec_bytes}")
        cnt = n_bytes // plain_rec_bytes
        epoch = self._get_epoch(kind)
        aad_pref = self._aad_prefix(kind)

        if self.session._use_native_aead:
            from horizonkv.native import native_encrypt_records

            sub_copy = self.session._copy_subkey_for_native(self.layer_idx, kind)
            try:
                res = native_encrypt_records(
                    sub_copy, aad_pref, epoch, start_idx, plain_bytes, plain_rec_bytes
                )
            finally:
                _zero_bytearray(sub_copy)
            if res is not None:
                return res

        aead = self.session._get_aead(self.layer_idx, kind)
        disk_sz = plain_rec_bytes + L4_HEADER_BYTES
        out = bytearray(cnt * disk_sz)
        mv = memoryview(plain_bytes)
        pack_nonce = struct.Struct(">IQ").pack
        pack_epoch = struct.Struct(">I").pack

        for i in range(cnt):
            rec_id = start_idx + i
            nonce = pack_nonce(epoch, rec_id)
            aad = aad_pref + nonce
            pt = mv[i * plain_rec_bytes : (i + 1) * plain_rec_bytes]
            # cryptography AESGCM.encrypt returns ciphertext || 16-byte tag (zero-copy wire layout!)
            ct_tag = aead.encrypt(nonce, pt, aad)
            off = i * disk_sz
            out[off : off + 4] = pack_epoch(epoch)
            out[off + 4 : off + disk_sz] = ct_tag
        return bytes(out)

    def decrypt_records(
        self,
        kind: str,
        start_idx: int,
        enc_bytes: bytes | memoryview,
        plain_rec_bytes: int,
    ) -> bytes:
        """Decrypt and authenticate `cnt` contiguous fixed-size records starting at `start_idx` (fail-closed)."""
        disk_sz = plain_rec_bytes + L4_HEADER_BYTES
        n_bytes = len(enc_bytes)
        if n_bytes == 0:
            return b""
        if start_idx < 0:
            raise L4IntegrityError(f"Invalid negative start_idx {start_idx} for layer {self.layer_idx} {kind!r}.")
        if n_bytes % disk_sz != 0:
            raise L4IntegrityError(
                f"Encrypted buffer length {n_bytes} for layer {self.layer_idx} {kind!r} "
                f"is not a multiple of encrypted record size {disk_sz}."
            )
        cnt = n_bytes // disk_sz
        max_epoch, floors = self._get_epoch_bounds(kind)
        aad_pref = self._aad_prefix(kind)

        if self.session._use_native_aead:
            from horizonkv.native import native_decrypt_records

            sub_copy = self.session._copy_subkey_for_native(self.layer_idx, kind)
            try:
                rc, plain_out, fail_id = native_decrypt_records(
                    sub_copy, aad_pref, max_epoch, floors, start_idx, enc_bytes, plain_rec_bytes
                )
            finally:
                _zero_bytearray(sub_copy)
            if rc == 0 and plain_out is not None:
                return plain_out
            if rc == -2:
                raise L4IntegrityError(
                    f"Rollback/replay or invalid write_epoch detected on layer {self.layer_idx} {kind!r} record {fail_id}."
                )
            if rc == -3:
                raise L4IntegrityError(
                    f"AES-256-GCM auth failed on layer {self.layer_idx} {kind!r} record {fail_id} "
                    "(possible tampering, block swap, corruption, or wrong session key)."
                )
            if rc == -4:
                raise L4IntegrityError(
                    f"Out-of-bounds record index on layer {self.layer_idx} {kind!r} record {fail_id}."
                )

        aead = self.session._get_aead(self.layer_idx, kind)
        invalid_tag = self.session._invalid_tag_cls
        out = bytearray(cnt * plain_rec_bytes)
        mv = memoryview(enc_bytes)
        unpack_epoch = struct.Struct(">I").unpack_from
        pack_nonce = struct.Struct(">IQ").pack

        for i in range(cnt):
            rec_id = start_idx + i
            off = i * disk_sz
            (epoch,) = unpack_epoch(mv, off)
            self._check_epoch(rec_id, epoch, max_epoch, floors, self.layer_idx, kind)
            nonce = pack_nonce(epoch, rec_id)
            aad = aad_pref + nonce
            # Zero-copy memoryview slice [ciphertext || 16-byte tag] passed straight to OpenSSL AESGCM
            try:
                pt = aead.decrypt(nonce, mv[off + 4 : off + disk_sz], aad)
            except invalid_tag as exc:
                raise L4IntegrityError(
                    f"AES-256-GCM auth failed on layer {self.layer_idx} {kind!r} record {rec_id} "
                    "(possible tampering, block swap, corruption, or wrong session key)."
                ) from exc
            if len(pt) != plain_rec_bytes:
                raise L4IntegrityError(
                    f"Decrypted record length mismatch on layer {self.layer_idx} {kind!r} record {rec_id}."
                )
            out[i * plain_rec_bytes : (i + 1) * plain_rec_bytes] = pt
        return bytes(out)

    def decrypt_selected_records(
        self,
        kind: str,
        span_start_idx: int,
        enc_span_bytes: bytes | memoryview,
        plain_rec_bytes: int,
        rel_indices: Any,
    ) -> bytes:
        """Decrypt ONLY requested relative indices within a gap-bridged coalesced pread span (fail-closed)."""
        disk_sz = plain_rec_bytes + L4_HEADER_BYTES
        n_bytes = len(enc_span_bytes)
        if span_start_idx < 0:
            raise L4IntegrityError(f"Invalid negative span_start_idx {span_start_idx} for layer {self.layer_idx} {kind!r}.")
        if n_bytes % disk_sz != 0:
            raise L4IntegrityError(
                f"Encrypted span length {n_bytes} for layer {self.layer_idx} {kind!r} "
                f"is not a multiple of {disk_sz}."
            )
        span_cnt = n_bytes // disk_sz
        rel_list = [int(x) for x in rel_indices]
        cnt = len(rel_list)
        if cnt == 0:
            return b""
        max_epoch, floors = self._get_epoch_bounds(kind)
        aad_pref = self._aad_prefix(kind)

        if self.session._use_native_aead:
            from horizonkv.native import native_decrypt_records

            sub_copy = self.session._copy_subkey_for_native(self.layer_idx, kind)
            try:
                rc, plain_out, fail_id = native_decrypt_records(
                    sub_copy,
                    aad_pref,
                    max_epoch,
                    floors,
                    span_start_idx,
                    enc_span_bytes,
                    plain_rec_bytes,
                    rel_indices=rel_list,
                )
            finally:
                _zero_bytearray(sub_copy)
            if rc == 0 and plain_out is not None:
                return plain_out
            if rc == -2:
                raise L4IntegrityError(
                    f"Rollback/replay or invalid write_epoch detected on layer {self.layer_idx} {kind!r} record {fail_id}."
                )
            if rc == -3:
                raise L4IntegrityError(
                    f"AES-256-GCM auth failed on layer {self.layer_idx} {kind!r} record {fail_id} "
                    "(possible tampering, block swap, corruption, or wrong session key)."
                )
            if rc == -4:
                raise L4IntegrityError(
                    f"Selected relative index out of bounds for span {span_cnt} on layer {self.layer_idx} {kind!r}."
                )

        aead = self.session._get_aead(self.layer_idx, kind)
        invalid_tag = self.session._invalid_tag_cls
        out = bytearray(cnt * plain_rec_bytes)
        mv = memoryview(enc_span_bytes)
        unpack_epoch = struct.Struct(">I").unpack_from
        pack_nonce = struct.Struct(">IQ").pack

        for out_i, rel in enumerate(rel_list):
            if rel < 0 or rel >= span_cnt:
                raise L4IntegrityError(f"Selected relative index {rel} out of bounds for span {span_cnt}.")
            rec_id = span_start_idx + rel
            off = rel * disk_sz
            (epoch,) = unpack_epoch(mv, off)
            self._check_epoch(rec_id, epoch, max_epoch, floors, self.layer_idx, kind)
            nonce = pack_nonce(epoch, rec_id)
            aad = aad_pref + nonce
            try:
                pt = aead.decrypt(nonce, mv[off + 4 : off + disk_sz], aad)
            except invalid_tag as exc:
                raise L4IntegrityError(
                    f"AES-256-GCM auth failed on layer {self.layer_idx} {kind!r} record {rec_id} "
                    "(possible tampering, block swap, corruption, or wrong session key)."
                ) from exc
            if len(pt) != plain_rec_bytes:
                raise L4IntegrityError(
                    f"Decrypted record length mismatch on layer {self.layer_idx} {kind!r} record {rec_id}."
                )
            out[out_i * plain_rec_bytes : (out_i + 1) * plain_rec_bytes] = pt
        return bytes(out)
