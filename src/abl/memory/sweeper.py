"""G.3 — MemorySweeper: periodic cleanup with condensation for dying Planet memories."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

from abl.memory.gravity import (
    METEOR_TTL_S,
    PLANET_TTL_S,
    GravityTier,
    MemoryGravityClassifier,
    MemoryGravityMeta,
)
from abl.memory.promotion import GravityPromotionEngine

logger = logging.getLogger(__name__)

DEFAULT_SWEEP_INTERVAL_S = 900  # 15 minutes
CONDENSATION_AGE_THRESHOLD_S = 25 * 24 * 3600  # 25 days — dying planets
SIMILARITY_MERGE_THRESHOLD = 0.9


class SweepResult(BaseModel):
    """Frozen result of a single sweep cycle."""

    model_config = ConfigDict(frozen=True)

    timestamp: float = 0.0
    gas_deleted: int = 0
    meteor_deleted: int = 0
    planet_condensed: int = 0
    planet_deleted: int = 0
    star_skipped: int = 0
    condensed_entries_created: int = 0
    total_processed: int = 0


class MemorySweeper:
    """Scheduled periodic cleanup of memory entries by gravity tier.

    Constructor injection:
      classifier — MemoryGravityClassifier
      promotion_engine — GravityPromotionEngine
      sweep_interval — seconds between sweeps (default 15 min)
      _clock_fn — injectable time source
      _similarity_fn — callable(str, str) → float for related memory merging
      _lis_summarize_fn — callable(str) → str for condensation summaries
      _memory_content_fn — callable(memory_id) → str | None for reading memory content
    """

    def __init__(
        self,
        classifier: MemoryGravityClassifier,
        promotion_engine: GravityPromotionEngine,
        sweep_interval: int = DEFAULT_SWEEP_INTERVAL_S,
        _clock_fn: Callable[[], float] | None = None,
        _similarity_fn: Callable[[str, str], float] | None = None,
        _lis_summarize_fn: Callable[[str], str] | None = None,
        _memory_content_fn: Callable[[str], str | None] | None = None,
    ) -> None:
        self._classifier = classifier
        self._promotion = promotion_engine
        self._sweep_interval = sweep_interval
        self._clock = _clock_fn or time.time
        self._similarity = _similarity_fn or (lambda a, b: 0.0)
        self._summarize = _lis_summarize_fn or (lambda content: f"Summary: {content[:100]}")
        self._get_content = _memory_content_fn or (lambda mid: None)
        self._last_sweep: float = -sweep_interval  # ensures first sweep runs

    def should_sweep(self) -> bool:
        """Check if enough time has passed for a new sweep cycle."""
        return (self._clock() - self._last_sweep) >= self._sweep_interval

    def sweep(self) -> SweepResult:
        """Execute a full sweep cycle. Returns results."""
        now = self._clock()

        # Step 1: Run demotions first
        self._promotion.check_demotions()

        gas_deleted = self._sweep_gas()
        meteor_deleted = self._sweep_meteors()
        condensed, planet_deleted, entries_created = self._sweep_planets()
        star_skipped = len(self._classifier.get_by_tier("star"))

        total = gas_deleted + meteor_deleted + condensed + planet_deleted + star_skipped
        self._last_sweep = now

        result = SweepResult(
            timestamp=now,
            gas_deleted=gas_deleted,
            meteor_deleted=meteor_deleted,
            planet_condensed=condensed,
            planet_deleted=planet_deleted,
            star_skipped=star_skipped,
            condensed_entries_created=entries_created,
            total_processed=total,
        )
        logger.info(
            "Sweep complete: gas=%d meteor=%d planet_condensed=%d planet_deleted=%d star=%d",
            gas_deleted, meteor_deleted, condensed, planet_deleted, star_skipped,
        )
        return result

    def _sweep_gas(self) -> int:
        """Delete all Gas-tier entries."""
        gas_entries = self._classifier.get_by_tier("gas")
        for meta in gas_entries:
            self._classifier.remove(meta.memory_id)
        return len(gas_entries)

    def _sweep_meteors(self) -> int:
        """Delete expired Meteor-tier entries."""
        now = self._clock()
        deleted = 0
        for meta in self._classifier.get_by_tier("meteor"):
            elapsed = now - meta.last_accessed
            if elapsed >= METEOR_TTL_S:
                self._classifier.remove(meta.memory_id)
                deleted += 1
        return deleted

    def _sweep_planets(self) -> tuple[int, int, int]:
        """Condense or delete expired Planet-tier entries. Returns (condensed, deleted, new_entries)."""
        now = self._clock()
        condensed = 0
        deleted = 0
        entries_created = 0

        dying_planets: list[MemoryGravityMeta] = []
        for meta in self._classifier.get_by_tier("planet"):
            if meta.locked_by is not None:
                continue
            elapsed = now - meta.last_accessed
            if elapsed >= CONDENSATION_AGE_THRESHOLD_S:
                dying_planets.append(meta)

        if not dying_planets:
            return 0, 0, 0

        # Group related memories by similarity
        groups = self._group_related(dying_planets)

        for group in groups:
            if len(group) == 0:
                continue

            # Gather content for condensation
            contents = []
            source_ids = []
            for meta in group:
                content = self._get_content(meta.memory_id)
                if content:
                    contents.append(content)
                source_ids.append(meta.memory_id)

            if contents:
                # Generate condensed summary via Lis
                merged_content = " | ".join(contents)
                summary = self._summarize(merged_content)

                # Create new condensed entry as Meteor
                condensed_id = f"condensed_{int(now)}_{condensed}"
                self._classifier.ingest(condensed_id)
                self._classifier.record_access(condensed_id)  # → meteor
                self._classifier.set_condensed_from(condensed_id, source_ids)
                entries_created += 1

            # Delete originals
            for meta in group:
                self._classifier.remove(meta.memory_id)
                condensed += 1

        return condensed, deleted, entries_created

    def _group_related(self, entries: list[MemoryGravityMeta]) -> list[list[MemoryGravityMeta]]:
        """Group related memories by content similarity. Returns list of groups."""
        if not entries:
            return []

        used = set()
        groups: list[list[MemoryGravityMeta]] = []

        for i, entry_a in enumerate(entries):
            if entry_a.memory_id in used:
                continue

            group = [entry_a]
            used.add(entry_a.memory_id)

            content_a = self._get_content(entry_a.memory_id) or ""

            for j in range(i + 1, len(entries)):
                entry_b = entries[j]
                if entry_b.memory_id in used:
                    continue

                content_b = self._get_content(entry_b.memory_id) or ""
                if content_a and content_b:
                    sim = self._similarity(content_a, content_b)
                    if sim >= SIMILARITY_MERGE_THRESHOLD:
                        group.append(entry_b)
                        used.add(entry_b.memory_id)

            groups.append(group)

        return groups

    @property
    def sweep_interval(self) -> int:
        return self._sweep_interval
