from __future__ import annotations

import horizonkv.android_runtime as android_runtime
from horizonkv.android_runtime import AndroidRadixCache


def test_android_radix_cache_round_trips_llama_kv_state(tmp_path):
    cache = AndroidRadixCache(
        tmp_path / "cache",
        model_identity="model-a",
        page_tokens=16,
        abi="arm64-v8a",
    )
    try:
        prompt_tokens = [1, 7, 11, 23]
        kv_state = b"\x00llama-kv-state\xff"
        assert cache.lookup_kv_state(prompt_tokens) is None
        assert cache.store_kv_state(prompt_tokens, kv_state)
        assert cache.lookup_kv_state(prompt_tokens) == kv_state
        assert cache.lookup_kv_state(prompt_tokens + [29]) is None
    finally:
        cache.close()

    reopened = AndroidRadixCache(
        tmp_path / "cache",
        model_identity="model-a",
        page_tokens=16,
        abi="arm64-v8a",
    )
    try:
        assert reopened.lookup_kv_state(prompt_tokens) == kv_state
    finally:
        reopened.close()


def test_android_radix_cache_isolates_models_and_enforces_mobile_limits(
    tmp_path, monkeypatch
):
    cache_dir = tmp_path / "cache"
    first_model = AndroidRadixCache(
        cache_dir,
        model_identity="model-a",
        page_tokens=4,
        abi="arm64-v8a",
    )
    other_model = AndroidRadixCache(
        cache_dir,
        model_identity="model-b",
        page_tokens=4,
        abi="arm64-v8a",
    )
    other_abi = AndroidRadixCache(
        cache_dir,
        model_identity="model-a",
        page_tokens=4,
        abi="x86_64",
    )
    try:
        monkeypatch.setattr(android_runtime, "MAX_ANDROID_KV_STATE_BYTES", 8)
        assert first_model.store_kv_state([1, 2, 3], b"model-a")
        assert first_model.lookup_kv_state([1, 2, 3]) == b"model-a"
        monkeypatch.setattr(android_runtime, "MAX_ANDROID_KV_STATE_BYTES", 4)
        assert first_model.lookup_kv_state([1, 2, 3]) is None
        monkeypatch.setattr(android_runtime, "MAX_ANDROID_KV_STATE_BYTES", 8)
        assert other_model.lookup_kv_state([1, 2, 3]) is None
        assert other_abi.lookup_kv_state([1, 2, 3]) is None
        assert not first_model.store_kv_state([1, 2, 3, 4, 5], b"too long")
        assert first_model.lookup_kv_state([1, 2, 3, 4, 5]) is None
        assert not first_model.store_kv_state([1, 2], b"")
        assert not first_model.store_kv_state([1, 2], b"state-too-large")
    finally:
        first_model.close()
        other_model.close()
        other_abi.close()
