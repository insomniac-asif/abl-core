"""F.1 — ConfidenceScoring: every memory write includes confidence (0.0-1.0).

Low confidence → faster gravity decay. TTL multiplied by confidence.
Ensemble agreement feeds base confidence. Aurora proposes, Borea challenges.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

DEFAULT_CONFIDENCE = 0.5


class ConfidenceRecord(BaseModel):
    """Frozen confidence record for a memory entry."""
    model_config = ConfigDict(frozen=True)

    memory_id: str
    confidence: float  # 0.0-1.0
    source: str  # "default", "ensemble", "aurora_proposal", "borea_challenge"
    justification: str = ""
    timestamp: float = 0.0


class ConfidenceScorer:
    """Manages confidence scores for memory entries.

    Constructor:
        _clock_fn — injectable time source
    """

    def __init__(
        self,
        _clock_fn: Callable[[], float] | None = None,
        _on_change: Callable[[], None] | None = None,
    ) -> None:
        self._clock = _clock_fn or time.time
        self._scores: dict[str, ConfidenceRecord] = {}
        # Optional persistence hook: fired after every mutation of ``_scores`` so
        # the owner (Lis) can durably save the scores to disk. Default no-op keeps
        # the scorer standalone/test-friendly. See LisAgent._save_confidence.
        self._on_change = _on_change

    def _notify_change(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # persistence must never break scoring
                logger.warning("ConfidenceScorer on_change hook failed", exc_info=True)

    def assign_default(self, memory_id: str) -> ConfidenceRecord:
        """Assign default confidence (0.5) to a new memory."""
        record = ConfidenceRecord(
            memory_id=memory_id,
            confidence=DEFAULT_CONFIDENCE,
            source="default",
            timestamp=self._clock(),
        )
        self._scores[memory_id] = record
        self._notify_change()
        return record

    def assign_from_ensemble(self, memory_id: str, agreement_score: float) -> ConfidenceRecord:
        """Set confidence from ensemble agreement score."""
        record = ConfidenceRecord(
            memory_id=memory_id,
            confidence=_clamp(agreement_score),
            source="ensemble",
            timestamp=self._clock(),
        )
        self._scores[memory_id] = record
        self._notify_change()
        return record

    def propose(self, memory_id: str, confidence: float, justification: str = "") -> ConfidenceRecord:
        """Aurora proposes a confidence level."""
        record = ConfidenceRecord(
            memory_id=memory_id,
            confidence=_clamp(confidence),
            source="aurora_proposal",
            justification=justification,
            timestamp=self._clock(),
        )
        self._scores[memory_id] = record
        self._notify_change()
        return record

    def challenge(self, memory_id: str, new_confidence: float, justification: str) -> ConfidenceRecord:
        """Borea challenges — lowers confidence with required justification."""
        current = self._scores.get(memory_id)
        if current is None:
            current = self.assign_default(memory_id)

        clamped = _clamp(new_confidence)
        if clamped >= current.confidence:
            logger.info("Challenge ignored: new confidence %.2f >= current %.2f", clamped, current.confidence)
            return current

        record = ConfidenceRecord(
            memory_id=memory_id,
            confidence=clamped,
            source="borea_challenge",
            justification=justification,
            timestamp=self._clock(),
        )
        self._scores[memory_id] = record
        self._notify_change()
        return record

    def get(self, memory_id: str) -> ConfidenceRecord | None:
        return self._scores.get(memory_id)

    def get_confidence(self, memory_id: str) -> float:
        """Get confidence value, defaulting to DEFAULT_CONFIDENCE."""
        record = self._scores.get(memory_id)
        return record.confidence if record else DEFAULT_CONFIDENCE

    def effective_ttl(self, base_ttl_s: float, memory_id: str) -> float:
        """Calculate effective TTL: base_ttl × confidence."""
        confidence = self.get_confidence(memory_id)
        return base_ttl_s * confidence


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))
