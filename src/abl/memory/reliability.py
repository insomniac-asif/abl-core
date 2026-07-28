"""F.3 — SourceReliabilityScorer: tracks source reliability over time.

Every memory tagged with source. Confirmed facts boost score, wrong info lowers it.
"""

from __future__ import annotations

import logging
import sqlite3
import time
from typing import Callable

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

# Default reliability per source type
DEFAULT_RELIABILITY: dict[str, float] = {
    "agent": 0.7,
    "model": 0.6,
    "external": 0.5,
    "operator": 1.0,
}

CONFIRMATION_BOOST = 0.05
WRONG_PENALTY = 0.1
MAX_RELIABILITY = 1.0
MIN_RELIABILITY = 0.1


class SourceScore(BaseModel):
    """Frozen source reliability score."""
    model_config = ConfigDict(frozen=True)

    source_id: str
    source_type: str
    reliability: float
    confirmations: int
    wrongs: int


class SourceReliabilityScorer:
    """Tracks and updates source reliability scores.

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
            CREATE TABLE IF NOT EXISTS source_reliability (
                source_id TEXT PRIMARY KEY,
                source_type TEXT NOT NULL,
                reliability REAL NOT NULL,
                confirmations INTEGER DEFAULT 0,
                wrongs INTEGER DEFAULT 0,
                updated_at REAL
            )
        """)
        self._conn.commit()

    def register(self, source_id: str, source_type: str) -> float:
        """Register a source with default reliability. Returns initial score."""
        default = DEFAULT_RELIABILITY.get(source_type, 0.5)
        self._conn.execute(
            "INSERT OR IGNORE INTO source_reliability (source_id, source_type, reliability, updated_at) VALUES (?, ?, ?, ?)",
            (source_id, source_type, default, self._clock()),
        )
        self._conn.commit()
        return default

    def confirm(self, source_id: str) -> float:
        """Confirmed fact — boost reliability. Returns new score."""
        row = self._conn.execute(
            "SELECT reliability, confirmations FROM source_reliability WHERE source_id=?",
            (source_id,),
        ).fetchone()
        if row is None:
            return 0.5

        new_rel = min(MAX_RELIABILITY, row[0] + CONFIRMATION_BOOST)
        self._conn.execute(
            "UPDATE source_reliability SET reliability=?, confirmations=confirmations+1, updated_at=? WHERE source_id=?",
            (new_rel, self._clock(), source_id),
        )
        self._conn.commit()
        return new_rel

    def wrong(self, source_id: str) -> float:
        """Wrong prediction/fact — lower reliability. Returns new score."""
        row = self._conn.execute(
            "SELECT reliability FROM source_reliability WHERE source_id=?",
            (source_id,),
        ).fetchone()
        if row is None:
            return 0.5

        new_rel = max(MIN_RELIABILITY, row[0] - WRONG_PENALTY)
        self._conn.execute(
            "UPDATE source_reliability SET reliability=?, wrongs=wrongs+1, updated_at=? WHERE source_id=?",
            (new_rel, self._clock(), source_id),
        )
        self._conn.commit()
        return new_rel

    def get(self, source_id: str) -> SourceScore | None:
        """Get current reliability for a source."""
        row = self._conn.execute(
            "SELECT source_id, source_type, reliability, confirmations, wrongs FROM source_reliability WHERE source_id=?",
            (source_id,),
        ).fetchone()
        if row is None:
            return None
        return SourceScore(
            source_id=row[0], source_type=row[1], reliability=row[2],
            confirmations=row[3], wrongs=row[4],
        )

    def get_reliability(self, source_id: str) -> float:
        """Get reliability value, defaulting to 0.5."""
        row = self._conn.execute(
            "SELECT reliability FROM source_reliability WHERE source_id=?",
            (source_id,),
        ).fetchone()
        return row[0] if row else 0.5

    def effective_multiplier(self, source_id: str, confidence: float) -> float:
        """Combined TTL multiplier: reliability × confidence."""
        reliability = self.get_reliability(source_id)
        return reliability * confidence

    @staticmethod
    def format_score(score: float) -> str:
        """Format reliability score to 2 decimal places, capped to 0.10-1.00."""
        clamped = max(MIN_RELIABILITY, min(MAX_RELIABILITY, score))
        return f"{clamped:.2f}"

    def get_formatted(self, source_id: str) -> str:
        """Get formatted reliability score for display."""
        return self.format_score(self.get_reliability(source_id))

    def close(self) -> None:
        self._conn.close()
