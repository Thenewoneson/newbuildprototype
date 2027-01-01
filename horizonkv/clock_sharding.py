"""Clock-phased consistent hashing for whole HorizonKV radix archive roots.

The clock hands rotate the three hash-ring layers for display and for explicit
rebalance epochs. They never trigger storage migration automatically.
"""

from __future__ import annotations

import bisect
import hashlib
import sqlite3
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional, Sequence

__all__ = [
    "CLOCK_RING_NAMES",
    "DEFAULT_CLOCK_SHARDS",
    "ClockHandPhase",
    "ClockConsistentHash",
    "ClockShardRouter",
    "clock_hand_phase",
]

CLOCK_RING_NAMES = ("hour", "minutes", "seconds")
DEFAULT_CLOCK_SHARDS = tuple(f"hkv-{i:02d}" for i in range(1, 13))
_HASH_SPACE = 1 << 64
_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ClockHandPhase:
    """Normalized UTC clock-hand positions, each in ``[0.0, 1.0)``."""

    hour: float
    minutes: float
    seconds: float

    def as_dict(self) -> dict[str, float]:
        return {"hour": self.hour, "minutes": self.minutes, "seconds": self.seconds}


def _normalize_time(at: Optional[datetime]) -> datetime:
    value = datetime.now(timezone.utc) if at is None else at
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("Clock timestamps must be timezone-aware.")
    return value.astimezone(timezone.utc)


def clock_hand_phase(at: Optional[datetime] = None) -> ClockHandPhase:
    """Return real analog-clock hand phases for an aware timestamp, normalized to UTC."""
    dt = _normalize_time(at)
    elapsed = (
        dt.hour * 3600
        + dt.minute * 60
        + dt.second
        + dt.microsecond / 1_000_000.0
    )
    return ClockHandPhase(
        hour=(elapsed % (12 * 3600)) / (12 * 3600),
        minutes=(elapsed % 3600) / 3600,
        seconds=(elapsed % 60) / 60,
    )


def _key_bytes(key: bytes | bytearray | memoryview | str) -> bytes:
    if isinstance(key, str):
        value = key.strip().lower()
        if value.startswith("sha256:"):
            value = value[7:]
        if len(value) != 64:
            raise ValueError("Archive root key must be 32 bytes or 64 hexadecimal characters.")
        try:
            raw = bytes.fromhex(value)
        except ValueError as exc:
            raise ValueError("Archive root key must be 32 bytes or 64 hexadecimal characters.") from exc
    elif isinstance(key, (bytes, bytearray, memoryview)):
        raw = bytes(key)
    else:
        raise TypeError(f"Unsupported archive root key type: {type(key).__name__}")
    if len(raw) != 32:
        raise ValueError(f"Archive root key must be 32 bytes; got {len(raw)}.")
    return raw


def _digest64(data: bytes) -> int:
    return int.from_bytes(hashlib.sha256(data).digest()[:8], "big")


class ClockConsistentHash:
    """Three clock-rotating consistent-hash layers combined into one ring.

    Each layer contains virtual points for the same twelve shard IDs. Points
    rotate according to their clock hand, then the three point sets are merged
    into a single sorted continuum. Adding/removing a shard retains ordinary
    consistent-hash locality; rotating all layers is intended only for explicit
    rebalance epochs, not per-request placement.
    """

    def __init__(
        self,
        shard_ids: Sequence[str] = DEFAULT_CLOCK_SHARDS,
        *,
        virtual_nodes: int = 64,
    ) -> None:
        shards = tuple(str(shard).strip() for shard in shard_ids)
        if len(shards) != 12:
            raise ValueError(f"The clock ring requires exactly 12 shard IDs; got {len(shards)}.")
        if any(not shard for shard in shards) or len(set(shards)) != 12:
            raise ValueError("Shard IDs must be 12 unique, non-empty strings.")
        if isinstance(virtual_nodes, bool) or int(virtual_nodes) != virtual_nodes or virtual_nodes <= 0:
            raise ValueError("virtual_nodes must be a positive integer.")
        self.shard_ids = shards
        self.virtual_nodes = int(virtual_nodes)
        self.fingerprint = hashlib.sha256(
            (
                "hkv-clock-ring-v1\0"
                + str(self.virtual_nodes)
                + "\0"
                + "\0".join(self.shard_ids)
            ).encode("utf-8")
        ).hexdigest()

        rings: dict[str, tuple[tuple[int, str, int], ...]] = {}
        positions: dict[str, tuple[int, ...]] = {}
        for ring_name in CLOCK_RING_NAMES:
            points = []
            for shard_id in self.shard_ids:
                for vnode in range(self.virtual_nodes):
                    material = (
                        f"hkv-clock-point-v1\0{ring_name}\0{shard_id}\0{vnode}"
                    ).encode("utf-8")
                    points.append((_digest64(material), shard_id, vnode))
            sorted_points = tuple(sorted(points))
            rings[ring_name] = sorted_points
            positions[ring_name] = tuple(point[0] for point in sorted_points)
        self._rings = rings
        self._positions = positions

    def owner(
        self,
        key: bytes | bytearray | memoryview | str,
        at: Optional[datetime] = None,
    ) -> str:
        """Return the clockwise successor shard for a key at a clock phase."""
        key_hash = _digest64(b"hkv-clock-key-v1\0" + _key_bytes(key))
        phase = clock_hand_phase(at)
        candidates: list[tuple[int, str, str, int]] = []
        for ring_name in CLOCK_RING_NAMES:
            offset = int(getattr(phase, ring_name) * _HASH_SPACE) % _HASH_SPACE
            base_key_hash = (key_hash - offset) % _HASH_SPACE
            points = self._rings[ring_name]
            index = bisect.bisect_right(self._positions[ring_name], base_key_hash)
            if index == len(points):
                index = 0
            position, shard_id, vnode = points[index]
            rotated_position = (position + offset) % _HASH_SPACE
            distance = (rotated_position - key_hash) % _HASH_SPACE
            candidates.append((distance, ring_name, shard_id, vnode))
        return min(candidates)[2]


class ClockShardRouter:
    """Persistent root-level routing with explicit, resumable archive migrations.

    A root tree is indivisible: ``RadixColdStore`` requires each node's parent
    to be in the same store. ``migrate_archive`` must idempotently copy and
    verify the complete root tree to the target, leaving the source intact.
    Ownership is committed only after the callback succeeds; source cleanup is
    a separate operation after that commit. The in-memory owner table makes
    reads constant-time; after another process completes migrations, call
    ``refresh_routes()`` in this process before routing affected roots.
    """

    def __init__(
        self,
        state_path: str | Path,
        *,
        shard_ids: Sequence[str] = DEFAULT_CLOCK_SHARDS,
        virtual_nodes: int = 64,
    ) -> None:
        self.ring = ClockConsistentHash(shard_ids, virtual_nodes=virtual_nodes)
        self.state_path = Path(state_path)
        self.state_path.parent.mkdir(parents=True, exist_ok=True)
        self._db_lock = threading.RLock()
        self._migration_lock = threading.Lock()
        self._owner_cache: dict[str, str] = {}
        self._conn = sqlite3.connect(
            str(self.state_path), timeout=30.0, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute("PRAGMA busy_timeout=30000")
        try:
            self._initialize()
        except BaseException:
            self._conn.close()
            raise

    def _initialize(self) -> None:
        with self._db_lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS metadata (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS archives (
                    root_key TEXT PRIMARY KEY,
                    shard_id TEXT NOT NULL,
                    epoch INTEGER NOT NULL
                );
                CREATE TABLE IF NOT EXISTS epochs (
                    epoch INTEGER PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    status TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS pending_migrations (
                    root_key TEXT PRIMARY KEY,
                    source_shard TEXT NOT NULL,
                    target_shard TEXT NOT NULL,
                    epoch INTEGER NOT NULL
                );
                """
            )
            self._transaction()
            try:
                meta = dict(self._conn.execute("SELECT key, value FROM metadata").fetchall())
                if not meta:
                    now = _normalize_time(None).isoformat()
                    self._conn.executemany(
                        "INSERT INTO metadata(key, value) VALUES(?, ?)",
                        [
                            ("schema_version", str(_SCHEMA_VERSION)),
                            ("ring_fingerprint", self.ring.fingerprint),
                            ("current_phase", now),
                            ("active_epoch", ""),
                            ("last_epoch", "0"),
                        ],
                    )
                else:
                    if meta.get("schema_version") != str(_SCHEMA_VERSION):
                        raise ValueError(
                            f"Unsupported clock shard state schema: {meta.get('schema_version')!r}."
                        )
                    if meta.get("ring_fingerprint") != self.ring.fingerprint:
                        raise ValueError("Clock shard ring configuration differs from persisted state.")
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise

    def _transaction(self) -> None:
        self._conn.execute("BEGIN IMMEDIATE")

    @staticmethod
    def _normalize_root(root_key: bytes | bytearray | memoryview | str) -> str:
        return _key_bytes(root_key).hex()

    def register(
        self,
        root_key: bytes | bytearray | memoryview | str,
        *,
        shard_id: Optional[str] = None,
    ) -> str:
        """Register a root tree at its actual shard, or its current desired shard.

        Pass ``shard_id`` when registering an existing archive, so routing starts
        from its physical location rather than assuming it is already balanced.
        """
        root_hex = self._normalize_root(root_key)
        with self._db_lock:
            self._transaction()
            try:
                if self._conn.execute(
                    "SELECT 1 FROM pending_migrations LIMIT 1"
                ).fetchone():
                    raise RuntimeError("Cannot register archives while a migration epoch is pending.")
                if shard_id is None:
                    row = self._conn.execute(
                        "SELECT value FROM metadata WHERE key='current_phase'"
                    ).fetchone()
                    phase_at = datetime.fromisoformat(row["value"])
                    shard_id = self.ring.owner(root_hex, phase_at)
                if shard_id not in self.ring.shard_ids:
                    raise ValueError(f"Unknown clock shard ID: {shard_id!r}.")
                existing = self._conn.execute(
                    "SELECT shard_id FROM archives WHERE root_key=?", (root_hex,)
                ).fetchone()
                if existing is not None and existing["shard_id"] != shard_id:
                    raise ValueError(
                        f"Root {root_hex} is already registered on {existing['shard_id']!r}."
                    )
                self._conn.execute(
                    "INSERT OR IGNORE INTO archives(root_key, shard_id, epoch) VALUES(?, ?, 0)",
                    (root_hex, shard_id),
                )
                self._conn.commit()
                self._owner_cache[root_hex] = str(shard_id)
            except BaseException:
                self._conn.rollback()
                raise
        return shard_id

    def shard_for_root(self, root_key: bytes | bytearray | memoryview | str) -> str:
        """Return the persisted physical owner of a registered root tree."""
        root_hex = self._normalize_root(root_key)
        with self._db_lock:
            cached = self._owner_cache.get(root_hex)
            if cached is not None:
                return cached
            row = self._conn.execute(
                "SELECT shard_id FROM archives WHERE root_key=?", (root_hex,)
            ).fetchone()
        if row is None:
            raise KeyError(f"Unregistered archive root: {root_hex}.")
        owner = str(row["shard_id"])
        with self._db_lock:
            self._owner_cache[root_hex] = owner
        return owner

    def refresh_routes(self) -> int:
        """Refresh this process's in-memory root-to-shard routing table from SQLite."""
        with self._db_lock:
            rows = self._conn.execute(
                "SELECT root_key, shard_id FROM archives"
            ).fetchall()
            self._owner_cache = {
                str(row["root_key"]): str(row["shard_id"]) for row in rows
            }
        return len(self._owner_cache)

    def clock_phase(self, at: Optional[datetime] = None) -> ClockHandPhase:
        """Expose current real-time hand positions without changing archive placement."""
        return clock_hand_phase(at)

    def begin_epoch(self, at: Optional[datetime] = None) -> int:
        """Plan one explicit rebalance epoch using the clock phase at ``at``.

        Clock movement alone never changes owners. If an epoch was interrupted,
        finish it with ``migrate_pending`` before starting another.
        """
        dt = _normalize_time(at)
        phase_text = dt.isoformat()
        with self._db_lock:
            self._transaction()
            try:
                meta = dict(self._conn.execute("SELECT key, value FROM metadata").fetchall())
                if meta["active_epoch"]:
                    raise RuntimeError(
                        f"Migration epoch {meta['active_epoch']} is still pending."
                    )
                epoch = int(meta["last_epoch"]) + 1
                self._conn.execute(
                    "INSERT INTO epochs(epoch, timestamp, status) VALUES(?, ?, 'running')",
                    (epoch, phase_text),
                )
                archives = self._conn.execute(
                    "SELECT root_key, shard_id FROM archives ORDER BY root_key"
                ).fetchall()
                for archive in archives:
                    target = self.ring.owner(archive["root_key"], dt)
                    if target != archive["shard_id"]:
                        self._conn.execute(
                            """
                            INSERT INTO pending_migrations(root_key, source_shard, target_shard, epoch)
                            VALUES(?, ?, ?, ?)
                            """,
                            (archive["root_key"], archive["shard_id"], target, epoch),
                        )
                pending = self._conn.execute(
                    "SELECT COUNT(*) AS n FROM pending_migrations"
                ).fetchone()["n"]
                self._conn.execute(
                    "UPDATE metadata SET value=? WHERE key='last_epoch'", (str(epoch),)
                )
                if pending:
                    self._conn.execute(
                        "UPDATE metadata SET value=? WHERE key='active_epoch'", (str(epoch),)
                    )
                else:
                    self._conn.execute(
                        "UPDATE epochs SET status='complete' WHERE epoch=?", (epoch,)
                    )
                    self._conn.execute(
                        "UPDATE metadata SET value=? WHERE key='current_phase'", (phase_text,)
                    )
                self._conn.commit()
            except BaseException:
                self._conn.rollback()
                raise
        return epoch

    def migrate_pending(
        self,
        migrate_archive: Callable[[str, str, str], None],
        *,
        max_archives: Optional[int] = None,
    ) -> list[str]:
        """Copy pending root trees and commit their owners after each successful copy.

        ``migrate_archive(root_key, source_shard, target_shard)`` must be
        idempotent, verify the copied tree, and leave the source available until
        this method commits the new owner. If it raises, the migration remains
        pending and can be retried. Run one migration worker at a time; copied
        data may be retained at both locations if a process stops after the
        copy callback but before the ownership commit.
        """
        if not callable(migrate_archive):
            raise TypeError("migrate_archive must be callable.")
        if max_archives is not None and (
            isinstance(max_archives, bool) or int(max_archives) != max_archives or max_archives < 0
        ):
            raise ValueError("max_archives must be a non-negative integer or None.")
        completed: list[str] = []
        with self._migration_lock:
            with self._db_lock:
                rows = self._conn.execute(
                    """
                    SELECT root_key, source_shard, target_shard, epoch
                    FROM pending_migrations ORDER BY root_key
                    """
                ).fetchall()
            if max_archives is not None:
                rows = rows[: int(max_archives)]
            for row in rows:
                root_key = str(row["root_key"])
                source = str(row["source_shard"])
                target = str(row["target_shard"])
                migrate_archive(root_key, source, target)
                with self._db_lock:
                    self._transaction()
                    try:
                        self._conn.execute(
                            "UPDATE archives SET shard_id=?, epoch=? WHERE root_key=? AND shard_id=?",
                            (target, int(row["epoch"]), root_key, source),
                        )
                        if self._conn.execute("SELECT changes()").fetchone()[0] != 1:
                            raise RuntimeError(
                                f"Archive ownership changed during migration for root {root_key}."
                            )
                        self._conn.execute(
                            "DELETE FROM pending_migrations WHERE root_key=? AND epoch=?",
                            (root_key, int(row["epoch"])),
                        )
                        remaining = self._conn.execute(
                            "SELECT COUNT(*) FROM pending_migrations WHERE epoch=?",
                            (int(row["epoch"]),),
                        ).fetchone()[0]
                        if remaining == 0:
                            self._conn.execute(
                                "UPDATE epochs SET status='complete' WHERE epoch=?",
                                (int(row["epoch"]),),
                            )
                            timestamp = self._conn.execute(
                                "SELECT timestamp FROM epochs WHERE epoch=?",
                                (int(row["epoch"]),),
                            ).fetchone()["timestamp"]
                            self._conn.execute(
                                "UPDATE metadata SET value=? WHERE key='current_phase'",
                                (timestamp,),
                            )
                            self._conn.execute(
                                "UPDATE metadata SET value='' WHERE key='active_epoch'"
                            )
                        self._conn.commit()
                        self._owner_cache[root_key] = target
                    except BaseException:
                        self._conn.rollback()
                        raise
                completed.append(root_key)
        return completed

    def pending_migrations(self) -> list[tuple[str, str, str]]:
        """Return pending ``(root_key, source_shard, target_shard)`` migration tuples."""
        with self._db_lock:
            rows = self._conn.execute(
                """
                SELECT root_key, source_shard, target_shard
                FROM pending_migrations ORDER BY root_key
                """
            ).fetchall()
        return [
            (str(row["root_key"]), str(row["source_shard"]), str(row["target_shard"]))
            for row in rows
        ]

    def close(self) -> None:
        with self._db_lock:
            self._conn.close()

    def __enter__(self) -> "ClockShardRouter":
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()
