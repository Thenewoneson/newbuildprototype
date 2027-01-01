from __future__ import annotations

import bisect
import hashlib
from datetime import datetime, timedelta, timezone

import pytest

from horizonkv.clock_sharding import (
    CLOCK_RING_NAMES,
    DEFAULT_CLOCK_SHARDS,
    ClockConsistentHash,
    ClockShardRouter,
    clock_hand_phase,
)


def _ts(hour: int, minute: int, second: int) -> datetime:
    return datetime(2026, 12, 31, hour, minute, second, tzinfo=timezone.utc)


def test_three_ring_clock_phase_and_combined_12_shard_hash() -> None:
    assert CLOCK_RING_NAMES == ("hour", "minutes", "seconds")
    assert len(DEFAULT_CLOCK_SHARDS) == 12

    phase = clock_hand_phase(_ts(3, 15, 30) + timedelta(milliseconds=500))
    assert phase.hour == pytest.approx((3 * 3600 + 15 * 60 + 30.5) / (12 * 3600))
    assert phase.minutes == pytest.approx((15 * 60 + 30.5) / 3600)
    assert phase.seconds == pytest.approx(30.5 / 60)

    ring = ClockConsistentHash(virtual_nodes=8)
    key = bytes.fromhex("12" * 32)
    owner = ring.owner(key, _ts(3, 15, 30))
    assert owner in DEFAULT_CLOCK_SHARDS
    assert ring.owner(key, _ts(3, 15, 30)) == owner
    assert ring.owner(key, _ts(3, 15, 30).astimezone(timezone(timedelta(hours=2)))) == owner


def test_logarithmic_ring_lookup_matches_materialized_combined_ring() -> None:
    ring = ClockConsistentHash(virtual_nodes=8)
    test_times = (_ts(0, 0, 0), _ts(6, 30, 45), _ts(11, 59, 59))
    for key_byte in range(1, 21):
        key = bytes([key_byte]) * 32
        key_hash = int.from_bytes(
            hashlib.sha256(b"hkv-clock-key-v1\0" + key).digest()[:8], "big"
        )
        for at in test_times:
            phase = clock_hand_phase(at)
            combined = []
            for ring_name in CLOCK_RING_NAMES:
                offset = int(getattr(phase, ring_name) * (1 << 64)) % (1 << 64)
                for position, shard_id, vnode in ring._rings[ring_name]:
                    combined.append(
                        ((position + offset) % (1 << 64), ring_name, shard_id, vnode)
                    )
            combined.sort()
            positions = [item[0] for item in combined]
            expected_index = bisect.bisect_right(positions, key_hash)
            if expected_index == len(combined):
                expected_index = 0
            assert ring.owner(key, at) == combined[expected_index][2]


def test_clock_phase_requires_aware_time_and_ring_requires_12_unique_shards() -> None:
    with pytest.raises(ValueError, match="timezone-aware"):
        clock_hand_phase(datetime(2026, 12, 31, 3, 15, 30))
    with pytest.raises(ValueError, match="exactly 12"):
        ClockConsistentHash(DEFAULT_CLOCK_SHARDS[:11])
    with pytest.raises(ValueError, match="unique"):
        ClockConsistentHash(("same",) * 12)


def test_root_routing_stays_stable_until_explicit_epoch_and_resumes_migration(
    tmp_path,
) -> None:
    root = bytes.fromhex("ab" * 32).hex()
    ring = ClockConsistentHash(virtual_nodes=8)
    at = _ts(8, 42, 17)
    target = ring.owner(root, at)
    source = next(shard for shard in DEFAULT_CLOCK_SHARDS if shard != target)
    state_path = tmp_path / "clock-router.sqlite"

    router = ClockShardRouter(state_path, virtual_nodes=8)
    assert router.register(root, shard_id=source) == source
    assert router.shard_for_root(root) == source
    assert router.clock_phase(at) == clock_hand_phase(at)

    epoch = router.begin_epoch(at)
    assert epoch == 1
    assert router.shard_for_root(root) == source
    assert router.pending_migrations() == [(root, source, target)]

    with pytest.raises(RuntimeError, match="still pending"):
        router.begin_epoch(at + timedelta(seconds=1))
    with pytest.raises(RuntimeError, match="Cannot register"):
        router.register(bytes.fromhex("cd" * 32))

    def failed_copy(root_key: str, old: str, new: str) -> None:
        assert (root_key, old, new) == (root, source, target)
        raise OSError("simulated interrupted copy")

    with pytest.raises(OSError, match="interrupted"):
        router.migrate_pending(failed_copy)
    assert router.shard_for_root(root) == source
    assert router.pending_migrations() == [(root, source, target)]
    router.close()

    with ClockShardRouter(state_path, virtual_nodes=8) as resumed:
        copied: list[tuple[str, str, str]] = []

        def copy_root(root_key: str, old: str, new: str) -> None:
            copied.append((root_key, old, new))

        assert resumed.migrate_pending(copy_root) == [root]
        assert copied == [(root, source, target)]
        assert resumed.shard_for_root(root) == target
        assert resumed.pending_migrations() == []


def test_migration_batches_commit_only_after_copy_callback(tmp_path) -> None:
    router = ClockShardRouter(tmp_path / "batch.sqlite", virtual_nodes=4)
    roots = [bytes([value]) * 32 for value in (1, 2, 3)]
    at = _ts(11, 59, 59)
    for root in roots:
        target = router.ring.owner(root.hex(), at)
        source = next(shard for shard in DEFAULT_CLOCK_SHARDS if shard != target)
        router.register(root, shard_id=source)

    router.begin_epoch(at)
    pending_before = router.pending_migrations()
    assert len(pending_before) == len(roots)

    copied: list[str] = []
    assert router.migrate_pending(lambda key, _source, _target: copied.append(key), max_archives=1)
    assert len(copied) == 1
    assert len(router.pending_migrations()) == 2
    assert router.migrate_pending(lambda key, _source, _target: copied.append(key)) == [
        row[0] for row in pending_before[1:]
    ]
    assert router.pending_migrations() == []
    router.close()


def test_refresh_routes_updates_cached_owner_after_external_migration(tmp_path) -> None:
    state = tmp_path / "shared.sqlite"
    router_a = ClockShardRouter(state, virtual_nodes=4)
    router_b = ClockShardRouter(state, virtual_nodes=4)
    root = bytes.fromhex("ef" * 32).hex()
    at = _ts(6, 12, 4)
    target = router_a.ring.owner(root, at)
    source = next(shard for shard in DEFAULT_CLOCK_SHARDS if shard != target)
    router_a.register(root, shard_id=source)
    assert router_b.refresh_routes() == 1
    assert router_b.shard_for_root(root) == source

    router_a.begin_epoch(at)
    router_a.migrate_pending(lambda _key, _old, _new: None)
    assert router_b.shard_for_root(root) == source
    assert router_b.refresh_routes() == 1
    assert router_b.shard_for_root(root) == target
    router_a.close()
    router_b.close()


def test_router_rejects_ring_configuration_mismatch_on_reopen(tmp_path) -> None:
    state = tmp_path / "mismatch.sqlite"
    with ClockShardRouter(state, virtual_nodes=4):
        pass
    with pytest.raises(ValueError, match="configuration differs"):
        ClockShardRouter(state, virtual_nodes=5)
