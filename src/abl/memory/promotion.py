"""G.2 — GravityPromotionEngine: access-driven promotion and time-driven demotion."""

from __future__ import annotations

import logging
import time
from typing import Callable

from abl.memory.gravity import (
    METEOR_THRESHOLD,
    METEOR_TTL_S,
    PLANET_THRESHOLD,
    PLANET_TTL_S,
    STAR_THRESHOLD,
    GravityTier,
    MemoryGravityClassifier,
    MemoryGravityMeta,
)

logger = logging.getLogger(__name__)


class GravityPromotionEngine:
    """Handles promotion (access-driven) and demotion (time-driven) of memories.

    Promotion: triggered by record_read().
    Demotion: triggered by check_demotions() — only called during sweep cycles.

    Constructor injection:
      classifier — MemoryGravityClassifier from G.1
      _clock_fn — injectable time source
    """

    def __init__(
        self,
        classifier: MemoryGravityClassifier,
        _clock_fn: Callable[[], float] | None = None,
    ) -> None:
        self._classifier = classifier
        self._clock = _clock_fn or time.time
        self._promotion_log: list[tuple[str, str, str]] = []  # (memory_id, old_tier, new_tier)

    def record_read(self, memory_id: str) -> MemoryGravityMeta | None:
        """Record a memory read. Increments access, resets timestamp, promotes if threshold crossed.

        Returns updated metadata or None if memory not tracked.
        """
        old_meta = self._classifier.get_meta(memory_id)
        if old_meta is None:
            return None

        old_tier = old_meta.tier
        new_meta = self._classifier.record_access(memory_id)
        if new_meta is None:
            return None

        if new_meta.tier != old_tier:
            self._promotion_log.append((memory_id, old_tier, new_meta.tier))
            logger.info("Promoted %s: %s → %s (accesses=%d)",
                        memory_id, old_tier, new_meta.tier, new_meta.access_count)

        return new_meta

    def check_demotions(self) -> list[tuple[str, str, str]]:
        """Check all memories for time-based demotion. Returns list of (id, old_tier, new_tier).

        Only called during sweep cycles — never during active use.
        Demotion rules:
          Planet with no access for 30 days → Meteor
          Meteor with no access for 1 hour → Gas
          Star → never demoted
          Gas → already lowest (deleted by sweeper)
        """
        now = self._clock()
        demotions: list[tuple[str, str, str]] = []

        # Check Planets for demotion to Meteor
        for meta in self._classifier.get_by_tier("planet"):
            if meta.locked_by is not None:
                continue
            elapsed = now - meta.last_accessed
            if elapsed >= PLANET_TTL_S:
                self._demote(meta.memory_id, "planet", "meteor")
                demotions.append((meta.memory_id, "planet", "meteor"))

        # Check Meteors for demotion to Gas
        for meta in self._classifier.get_by_tier("meteor"):
            if meta.locked_by is not None:
                continue
            elapsed = now - meta.last_accessed
            if elapsed >= METEOR_TTL_S:
                self._demote(meta.memory_id, "meteor", "gas")
                demotions.append((meta.memory_id, "meteor", "gas"))

        return demotions

    def get_promotion_log(self) -> list[tuple[str, str, str]]:
        """Return the log of all promotions since engine creation."""
        return list(self._promotion_log)

    def _demote(self, memory_id: str, old_tier: str, new_tier: str) -> None:
        """Force a demotion by manipulating the classifier state."""
        entry = self._classifier._entries.get(memory_id)
        if entry is not None:
            entry["tier"] = new_tier
            # Reset access count to match new tier threshold
            if new_tier == "meteor":
                entry["access_count"] = min(entry["access_count"], PLANET_THRESHOLD - 1)
            elif new_tier == "gas":
                entry["access_count"] = 0
            logger.info("Demoted %s: %s → %s", memory_id, old_tier, new_tier)
