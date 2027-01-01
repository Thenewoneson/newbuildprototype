"""Android adapter which uses HorizonKV's canonical radix cold store."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

from horizonkv.radix import RadixColdStore

MAX_ANDROID_KV_STATE_BYTES = 32 * 1024 * 1024


class AndroidRadixCache:
    """Persist llama.cpp prompt-context snapshots as HorizonKV radix KV payloads."""

    def __init__(
        self,
        cache_dir: str | Path,
        *,
        model_identity: str,
        page_tokens: int,
        abi: str,
    ) -> None:
        if not model_identity:
            raise ValueError("model_identity must not be empty.")
        if page_tokens <= 0:
            raise ValueError("page_tokens must be greater than zero.")
        if not abi:
            raise ValueError("abi must not be empty.")
        self._store = RadixColdStore(
            cache_dir,
            page_tokens=page_tokens,
            model_fingerprint={
                "backend": "llama.cpp-cpu",
                "model_identity": model_identity,
            },
            layer_schema={
                "runtime": "newway-android",
                "cache_kind": "llama-context-state-v1",
                "llama_cpp_revision": "9965d267ddb48a24f3031691528c0a02b622bd99",
                "abi": abi,
            },
        )

    def lookup_kv_state(self, token_ids: Sequence[int]) -> bytes | None:
        tokens = [int(token) for token in token_ids]
        if not tokens or len(tokens) > self._store.page_tokens:
            return None
        node_keys, matched_tokens = self._store.lookup_prefix(tokens)
        if matched_tokens != len(tokens) or not node_keys:
            return None
        record = self._store.get_node(node_keys[-1])
        if record.n_tokens != len(tokens) or not record.kv_bytes:
            return None
        if len(record.kv_bytes) > MAX_ANDROID_KV_STATE_BYTES:
            return None
        return record.kv_bytes

    def store_kv_state(self, token_ids: Sequence[int], state: bytes) -> bool:
        tokens = [int(token) for token in token_ids]
        state_bytes = bytes(state)
        if (
            not tokens
            or len(tokens) > self._store.page_tokens
            or not state_bytes
            or len(state_bytes) > MAX_ANDROID_KV_STATE_BYTES
        ):
            return False
        self._store.put_node(
            self._store.root_key,
            tokens,
            kv_bytes=state_bytes,
        )
        return True

    def close(self) -> None:
        self._store.close()


_active_cache: AndroidRadixCache | None = None


def open_android_cache(
    cache_dir: str,
    model_identity: str,
    page_tokens: int,
    abi: str,
) -> AndroidRadixCache:
    """Open a cache for the selected model, closing the previous model's store."""
    global _active_cache
    if _active_cache is not None:
        _active_cache.close()
    _active_cache = AndroidRadixCache(
        cache_dir,
        model_identity=model_identity,
        page_tokens=page_tokens,
        abi=abi,
    )
    return _active_cache
