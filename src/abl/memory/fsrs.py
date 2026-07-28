"""FSRS-6 Memory Strength Model + RecallScheduler + Semantic Dedup.

v0.13 S5 — Memory Upgrade (AD-288, AD-289).

FSRS-6 dual-strength:
  - retrieval_strength: decays over time (half-life ~7 days)
  - storage_strength: accumulates with each access
  Memories that matter persist; unused ones fade.

Semantic dedup (AD-288):
  ChromaDB cosine similarity >0.92 → flag for merge.

RecallScheduler:
  Picks low-retrieval-strength memories for Dream Mode Feynman review.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID

from abl.memory.types import MemoryEntry

logger = logging.getLogger(__name__)


@dataclass
class MemoryStrength:
    """FSRS-6 dual-strength tracking for a memory entry."""
    entry_id: UUID
    retrieval_strength: float = 1.0   # Decays over time
    storage_strength: float = 1.0     # Accumulates with access
    last_accessed: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    access_count: int = 0

    def record_access(self) -> None:
        """Record a memory access — boosts both strengths."""
        self.access_count += 1
        self.storage_strength = min(10.0, self.storage_strength * 1.1)
        self.retrieval_strength = min(1.0, self.retrieval_strength + 0.2)
        self.last_accessed = datetime.now(timezone.utc)

    def apply_decay(self, half_life_days: float = 7.0) -> None:
        """Apply time-based decay to retrieval_strength."""
        now = datetime.now(timezone.utc)
        elapsed_days = (now - self.last_accessed).total_seconds() / 86400
        decay_factor = math.pow(0.5, elapsed_days / half_life_days)
        self.retrieval_strength = max(0.01, self.retrieval_strength * decay_factor)

    @property
    def is_archival_candidate(self) -> bool:
        """Memory with low retrieval AND low storage is an archival candidate."""
        return self.retrieval_strength < 0.2 and self.storage_strength < 0.5

    @property
    def is_review_candidate(self) -> bool:
        """Low retrieval but decent storage → worth reviewing in Dream Mode."""
        return self.retrieval_strength < 0.4 and self.storage_strength >= 0.5


class StrengthTracker:
    """In-memory tracker for FSRS-6 strength values."""

    def __init__(self) -> None:
        self._strengths: dict[UUID, MemoryStrength] = {}

    def get_or_create(self, entry_id: UUID) -> MemoryStrength:
        if entry_id not in self._strengths:
            self._strengths[entry_id] = MemoryStrength(entry_id=entry_id)
        return self._strengths[entry_id]

    def record_access(self, entry_id: UUID) -> MemoryStrength:
        strength = self.get_or_create(entry_id)
        strength.record_access()
        return strength

    def apply_decay_all(self, half_life_days: float = 7.0) -> int:
        """Apply decay to all tracked memories. Returns count decayed."""
        for s in self._strengths.values():
            s.apply_decay(half_life_days)
        return len(self._strengths)

    def get_review_candidates(self, max_count: int = 3) -> list[MemoryStrength]:
        """Get memories needing review — low retrieval, decent storage."""
        candidates = [s for s in self._strengths.values() if s.is_review_candidate]
        candidates.sort(key=lambda s: s.retrieval_strength)
        return candidates[:max_count]

    def get_archival_candidates(self) -> list[MemoryStrength]:
        """Get memories that could be archived — both strengths low."""
        return [s for s in self._strengths.values() if s.is_archival_candidate]


# ── Semantic Dedup (AD-288) ───────────────────────────────────────────────


@dataclass
class DedupResult:
    """Result of semantic deduplication check."""
    is_duplicate: bool
    similar_id: UUID | None = None
    similarity: float = 0.0


def find_similar_memories(
    content: str,
    memory_store: object,
    threshold: float = 0.92,
    max_results: int = 5,
) -> list[tuple[MemoryEntry, float]]:
    """Find memories semantically similar to content above threshold.

    Uses ChromaDB vector search. Returns list of (entry, similarity) tuples.
    """
    if not hasattr(memory_store, '_vector') or not hasattr(memory_store, '_structured'):
        return []

    try:
        results = memory_store._vector.search(query=content, top_k=max_results)
        similar = []
        for entry_id_str, distance in results:
            # ChromaDB returns L2 distance; convert to cosine similarity
            # For normalized vectors: similarity ≈ 1 - (distance² / 2)
            similarity = max(0.0, 1.0 - (distance * distance / 2))
            if similarity >= threshold:
                entry = memory_store._structured.get(UUID(entry_id_str))
                if entry is not None:
                    similar.append((entry, similarity))
        return similar
    except Exception:
        logger.warning("Semantic dedup search failed", exc_info=True)
        return []


def check_duplicate(
    content: str,
    memory_store: object,
    threshold: float = 0.92,
) -> DedupResult:
    """Check if content is a near-duplicate of an existing memory."""
    similar = find_similar_memories(content, memory_store, threshold, max_results=1)
    if similar:
        entry, sim = similar[0]
        return DedupResult(is_duplicate=True, similar_id=entry.id, similarity=sim)
    return DedupResult(is_duplicate=False)


# ── RecallScheduler ───────────────────────────────────────────────────────


class RecallScheduler:
    """Picks memories for Dream Mode Feynman distillation.

    Selects low-retrieval-strength memories that still have decent
    storage_strength (worth preserving). These are memories that
    ABL "knows" but hasn't accessed recently — prime for review.
    """

    def __init__(self, tracker: StrengthTracker) -> None:
        self._tracker = tracker

    def pick_for_review(self, max_count: int = 3) -> list[UUID]:
        """Return entry IDs of memories needing review."""
        candidates = self._tracker.get_review_candidates(max_count)
        return [c.entry_id for c in candidates]

    def pick_for_archival(self) -> list[UUID]:
        """Return entry IDs of memories that could be archived."""
        candidates = self._tracker.get_archival_candidates()
        return [c.entry_id for c in candidates]
