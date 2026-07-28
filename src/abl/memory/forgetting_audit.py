"""F.5 — ForgettingAudit: logs all forgetting actions for audit trail."""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Callable

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)


class ForgettingLogEntry(BaseModel):
    """Frozen log entry for a forget action."""
    model_config = ConfigDict(frozen=True)

    id: int
    topic: str
    memories_affected: int
    dependencies_pruned: int
    triggered_by: str
    recoverable_until: str
    permanent_deleted: bool
    timestamp: str


class ForgettingAudit:
    """Append-only audit log for forgetting actions.

    Constructor:
        db_path — SQLite path (or None for in-memory)
        _clock_fn — injectable time source
    """

    def __init__(
        self,
        db_path: str | None = None,
        _clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._clock = _clock_fn or time.time
        if db_path:
            self._conn = sqlite3.connect(db_path)
        else:
            self._conn = sqlite3.connect(":memory:")
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._setup()

    def _setup(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS forgetting_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                topic TEXT NOT NULL,
                memories_affected INTEGER,
                dependencies_pruned INTEGER,
                triggered_by TEXT,
                recoverable_until TEXT,
                permanent_deleted BOOLEAN DEFAULT FALSE,
                timestamp TEXT NOT NULL
            )
        """)
        self._conn.commit()

    def log_forget(
        self, topic: str, memories_affected: int, dependencies_pruned: int,
        triggered_by: str, recoverable_until: float,
    ) -> int:
        """Log a forget action. Returns log entry ID."""
        from datetime import datetime, timezone
        now = datetime.fromtimestamp(self._clock(), tz=timezone.utc).isoformat()
        recov = datetime.fromtimestamp(recoverable_until, tz=timezone.utc).isoformat()

        cursor = self._conn.execute(
            "INSERT INTO forgetting_log (topic, memories_affected, dependencies_pruned, triggered_by, recoverable_until, timestamp) VALUES (?, ?, ?, ?, ?, ?)",
            (topic, memories_affected, dependencies_pruned, triggered_by, recov, now),
        )
        self._conn.commit()
        return cursor.lastrowid

    def log_permanent_delete(self, topic: str) -> None:
        """Mark a topic as permanently deleted."""
        self._conn.execute(
            "UPDATE forgetting_log SET permanent_deleted=TRUE WHERE topic=?",
            (topic,),
        )
        self._conn.commit()

    def get_recent(self, limit: int = 20) -> list[ForgettingLogEntry]:
        """Get recent forgetting actions."""
        rows = self._conn.execute(
            "SELECT id, topic, memories_affected, dependencies_pruned, triggered_by, recoverable_until, permanent_deleted, timestamp FROM forgetting_log ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
        return [
            ForgettingLogEntry(
                id=r[0], topic=r[1], memories_affected=r[2], dependencies_pruned=r[3],
                triggered_by=r[4], recoverable_until=r[5], permanent_deleted=bool(r[6]),
                timestamp=r[7],
            )
            for r in rows
        ]

    def get_pending_recovery(self) -> list[ForgettingLogEntry]:
        """Get entries still within recovery window (not permanently deleted)."""
        rows = self._conn.execute(
            "SELECT id, topic, memories_affected, dependencies_pruned, triggered_by, recoverable_until, permanent_deleted, timestamp FROM forgetting_log WHERE permanent_deleted=FALSE ORDER BY id DESC",
        ).fetchall()
        return [
            ForgettingLogEntry(
                id=r[0], topic=r[1], memories_affected=r[2], dependencies_pruned=r[3],
                triggered_by=r[4], recoverable_until=r[5], permanent_deleted=bool(r[6]),
                timestamp=r[7],
            )
            for r in rows
        ]

    def close(self) -> None:
        self._conn.close()
