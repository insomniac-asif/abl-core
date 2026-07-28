"""G.1 — MemoryGravityClassifier: Star/Planet/Meteor/Gas tier system for memory lifecycle.

Tiers:
  Star   (4) — 10+ accesses OR manual lock. Permanent.
  Planet (3) — 3-9 accesses. 30-day TTL from last access.
  Meteor (2) — 1-2 accesses. 1-hour TTL from last access.
  Gas    (1) — 0 accesses (never read). Deleted on next sweep.
"""

from __future__ import annotations

import logging
import time
from enum import IntEnum
from typing import Any, Callable, Literal

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

# Promotion thresholds
METEOR_THRESHOLD = 1   # 1+ accesses
PLANET_THRESHOLD = 3   # 3+ accesses
STAR_THRESHOLD = 10    # 10+ accesses

# TTL in seconds
PLANET_TTL_S = 30 * 24 * 3600  # 30 days
METEOR_TTL_S = 3600             # 1 hour

GravityTier = Literal["star", "planet", "meteor", "gas"]

_TIER_RANK: dict[GravityTier, int] = {"gas": 1, "meteor": 2, "planet": 3, "star": 4}


class MemoryGravityMeta(BaseModel):
    """Frozen gravity metadata for a single memory entry."""

    model_config = ConfigDict(frozen=True)

    memory_id: str
    tier: GravityTier = "gas"
    access_count: int = 0
    created_at: float = 0.0
    last_accessed: float = 0.0
    locked_by: str | None = None  # "operator" for Star lock
    condensed_from: list[str] | None = None  # IDs of memories this was condensed from


class MemoryGravityClassifier:
    """Classifies memory entries into gravity tiers based on access patterns.

    Constructor injection:
      _clock_fn — injectable time source (default: time.time)
    """

    def __init__(
        self,
        _clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._clock = _clock_fn or time.time
        self._entries: dict[str, dict[str, Any]] = {}  # memory_id → mutable state

    def ingest(self, memory_id: str) -> MemoryGravityMeta:
        """Register a new memory. Starts as Gas (never accessed)."""
        now = self._clock()
        self._entries[memory_id] = {
            "tier": "gas",
            "access_count": 0,
            "created_at": now,
            "last_accessed": now,
            "locked_by": None,
            "condensed_from": None,
        }
        logger.debug("Memory ingested as Gas: %s", memory_id)
        return self.get_meta(memory_id)  # type: ignore[return-value]

    def classify(self, memory_id: str) -> GravityTier:
        """Compute and return the current tier for a memory based on access count."""
        entry = self._entries.get(memory_id)
        if entry is None:
            return "gas"

        # Star-locked memories stay Star regardless of access count
        if entry["locked_by"] is not None:
            entry["tier"] = "star"
            return "star"

        count = entry["access_count"]
        if count >= STAR_THRESHOLD:
            entry["tier"] = "star"
        elif count >= PLANET_THRESHOLD:
            entry["tier"] = "planet"
        elif count >= METEOR_THRESHOLD:
            entry["tier"] = "meteor"
        else:
            entry["tier"] = "gas"

        return entry["tier"]

    def record_access(self, memory_id: str) -> MemoryGravityMeta | None:
        """Record a read access. Increments count, resets last_accessed, reclassifies."""
        entry = self._entries.get(memory_id)
        if entry is None:
            return None

        entry["access_count"] += 1
        entry["last_accessed"] = self._clock()
        self.classify(memory_id)
        return self.get_meta(memory_id)

    def star_lock(self, memory_id: str, locked_by: str = "operator") -> MemoryGravityMeta | None:
        """Manually lock a memory as Star. Only unlockable by the locker."""
        entry = self._entries.get(memory_id)
        if entry is None:
            return None

        entry["locked_by"] = locked_by
        entry["tier"] = "star"
        logger.info("Star-locked memory %s by %s", memory_id, locked_by)
        return self.get_meta(memory_id)

    def star_unlock(self, memory_id: str, unlocked_by: str = "operator") -> MemoryGravityMeta | None:
        """Unlock a Star-locked memory. Only the original locker can unlock."""
        entry = self._entries.get(memory_id)
        if entry is None:
            return None

        if entry["locked_by"] != unlocked_by:
            logger.warning("Cannot unlock %s: locked by %s, unlock attempted by %s",
                           memory_id, entry["locked_by"], unlocked_by)
            return self.get_meta(memory_id)

        entry["locked_by"] = None
        self.classify(memory_id)  # reclassify based on access count
        return self.get_meta(memory_id)

    def get_meta(self, memory_id: str) -> MemoryGravityMeta | None:
        """Get frozen gravity metadata for a memory."""
        entry = self._entries.get(memory_id)
        if entry is None:
            return None
        return MemoryGravityMeta(
            memory_id=memory_id,
            tier=entry["tier"],
            access_count=entry["access_count"],
            created_at=entry["created_at"],
            last_accessed=entry["last_accessed"],
            locked_by=entry["locked_by"],
            condensed_from=entry["condensed_from"],
        )

    def get_by_tier(self, tier: GravityTier) -> list[MemoryGravityMeta]:
        """Get all memories in a specific tier."""
        return [
            self.get_meta(mid)  # type: ignore[misc]
            for mid, entry in self._entries.items()
            if entry["tier"] == tier
        ]

    def get_expired(self) -> list[MemoryGravityMeta]:
        """Get all memories whose TTL has expired (for sweep)."""
        now = self._clock()
        expired = []
        for mid, entry in self._entries.items():
            if entry["locked_by"] is not None:
                continue  # Star-locked never expires
            tier = entry["tier"]
            elapsed = now - entry["last_accessed"]
            if tier == "gas":
                expired.append(self.get_meta(mid))  # type: ignore[arg-type]
            elif tier == "meteor" and elapsed >= METEOR_TTL_S:
                expired.append(self.get_meta(mid))  # type: ignore[arg-type]
            elif tier == "planet" and elapsed >= PLANET_TTL_S:
                expired.append(self.get_meta(mid))  # type: ignore[arg-type]
        return expired

    def remove(self, memory_id: str) -> None:
        """Remove a memory from gravity tracking."""
        self._entries.pop(memory_id, None)

    def count(self) -> int:
        """Total tracked memories."""
        return len(self._entries)

    def set_condensed_from(self, memory_id: str, source_ids: list[str]) -> None:
        """Mark a memory as condensed from source memories."""
        entry = self._entries.get(memory_id)
        if entry is not None:
            entry["condensed_from"] = source_ids
