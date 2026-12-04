"""F.2 — ContradictionDetector: detects contradictions between new and existing memories.

Star-locked contradictions → Sun Channel L2. Non-locked → newer/higher confidence wins.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any, Callable

try:
    from pydantic import BaseModel
except ModuleNotFoundError as exc:
    if exc.name != "pydantic":
        raise
    BaseModel = None

if BaseModel is not None and hasattr(BaseModel, "model_dump"):
    from pydantic import ConfigDict, field_serializer, field_validator
else:
    # Pydantic v1 may export ConfigDict, but cannot enforce the v2 contract.
    BaseModel = None

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.8


class ResolutionState(str, Enum):
    PENDING = "PENDING"
    RETIREMENT_PENDING = "RETIREMENT_PENDING"
    ASIF_RESOLVED = "ASIF_RESOLVED"
    AUTO_RESOLVED = "AUTO_RESOLVED"


def _validate_resolution(value: Any) -> ResolutionState:
    if not isinstance(value, str):
        raise ValueError("resolution must be a string or ResolutionState")
    return ResolutionState(value)


if BaseModel is not None:
    class Contradiction(BaseModel):
        """Frozen record; RETIREMENT_PENDING retains intent for an owner's retry.

        Only AUTO_RESOLVED acknowledges durable automatic retirement. PENDING
        awaits an operator decision; no retry is scheduled by this record.
        """
        model_config = ConfigDict(frozen=True)

        existing_id: str
        new_id: str
        topic: str
        similarity: float
        resolution: ResolutionState
        action: str  # Escalation, acknowledged winner, or retirement failure/unavailability.
        retirement_id: str | None = None
        retirement_reason: str | None = None

        @field_validator("resolution", mode="before")
        @classmethod
        def validate_resolution(cls, value: Any) -> ResolutionState:
            return _validate_resolution(value)

        @field_serializer("resolution")
        def serialize_resolution(self, value: ResolutionState) -> str:
            return value.value
else:
    @dataclass(frozen=True)
    class Contradiction:
        """Validated excerpt record when Pydantic's v2 API is unavailable."""

        existing_id: str
        new_id: str
        topic: str
        similarity: float
        resolution: ResolutionState
        action: str
        retirement_id: str | None = None
        retirement_reason: str | None = None

        def __post_init__(self) -> None:
            for name in ("existing_id", "new_id", "topic", "action"):
                if not isinstance(getattr(self, name), str):
                    raise ValueError(f"{name} must be a string")
            for name in ("retirement_id", "retirement_reason"):
                value = getattr(self, name)
                if value is not None and not isinstance(value, str):
                    raise ValueError(f"{name} must be a string or None")
            try:
                similarity = float(self.similarity)
                resolution = _validate_resolution(self.resolution)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError("invalid similarity or resolution") from exc
            object.__setattr__(self, "similarity", similarity)
            object.__setattr__(self, "resolution", resolution)

        def model_dump(self, *, mode: str = "python") -> dict[str, Any]:
            data = asdict(self)
            data["resolution"] = self.resolution.value
            return data

        def model_dump_json(self) -> str:
            return json.dumps(self.model_dump(mode="json"), ensure_ascii=False,
                              separators=(",", ":"))

        @classmethod
        def model_validate_json(cls, data: str | bytes | bytearray) -> Contradiction:
            return cls(**json.loads(data))


class ContradictionDetector:
    """Detects and resolves contradictions between memories.

    Constructor:
        memory_store — for querying existing memories
        gravity_classifier — for tier checks
        confidence_scorer — for confidence comparison
        _similarity_fn — injectable similarity function
        _contradiction_fn — injectable contradiction check (returns True if contradicting)
        _sun_channel_fn — injectable Sun Channel L2 callback
        _retire_fn — receives str(memory_id) and reason; must return only after
            durable retirement, or raise on failure

    Retirement failures/unavailability are logged as RETIREMENT_PENDING with
    their target and reason, for explicit owner retry. Non-escalation alone is
    not evidence that a losing memory was retired.
    """

    def __init__(
        self,
        memory_store: Any = None,
        gravity_classifier: Any = None,
        confidence_scorer: Any = None,
        _similarity_fn: Callable[[str, str], float] | None = None,
        _contradiction_fn: Callable[[str, str], bool] | None = None,
        _sun_channel_fn: Callable[[str, dict[str, Any]], None] | None = None,
        _retire_fn: Callable[[str, str], None] | None = None,
        _on_change: Callable[[], None] | None = None,
    ) -> None:
        self._store = memory_store
        self._gravity = gravity_classifier
        self._confidence = confidence_scorer
        self._similarity_fn = _similarity_fn or _keyword_similarity
        self._contradiction_fn = _contradiction_fn or _keyword_negation
        self._sun_channel_fn = _sun_channel_fn
        # Called to actually RETIRE the losing memory when a contradiction
        # auto-resolves (newer/existing/gas). Without this, the detector only
        # classifies and the stale memory keeps getting recalled (the Jordan bug).
        self._retire_fn = _retire_fn
        self._contradictions: list[Contradiction] = []
        # Optional persistence hook: fired after every append to ``_contradictions``
        # so the owner (Lis) can durably save the contradiction log to disk. Default
        # no-op keeps the detector standalone/test-friendly. See
        # LisAgent._save_contradictions.
        self._on_change = _on_change

    def _notify_change(self) -> None:
        if self._on_change is not None:
            try:
                self._on_change()
            except Exception:  # persistence must never break detection
                logger.warning("ContradictionDetector on_change hook failed", exc_info=True)

    def check(self, new_id: str, new_content: str, new_confidence: float = 0.5) -> list[Contradiction]:
        """Check new memory against existing for contradictions."""
        if self._store is None:
            return []

        results: list[Contradiction] = []
        try:
            existing = self._store.query(top_k=50)
        except Exception:
            return []

        for entry in existing:
            if str(entry.id) == new_id:
                continue

            sim = self._similarity_fn(new_content, entry.content)
            if sim < SIMILARITY_THRESHOLD:
                continue

            if not self._contradiction_fn(new_content, entry.content):
                continue

            # Contradiction found — select a proposed winner.
            existing_tier = self._get_tier(str(entry.id))
            existing_confidence = self._get_confidence(str(entry.id))
            topic = new_content[:100]
            resolution = ResolutionState.PENDING
            retirement_id = retirement_reason = None

            if existing_tier == "star":
                # Star-locked → escalate to the operator
                action = "escalated"
                if self._sun_channel_fn:
                    self._sun_channel_fn("contradiction_star_locked", {
                        "existing_id": str(entry.id),
                        "new_id": new_id,
                        "topic": topic,
                    })
            elif existing_tier == "gas":
                action = "gas_replaced"
            elif new_confidence > existing_confidence:
                action = "newer_wins"
            else:
                action = "existing_wins"

            # Actually RETIRE the loser so it stops being recalled — not just
            # classified. newer_wins/gas_replaced retire the existing memory;
            # existing_wins retires the just-written one. star is escalated to
            # the operator (above), never auto-retired.
            if action != "escalated":
                loser = (
                    str(entry.id)
                    if action in ("newer_wins", "gas_replaced")
                    else new_id
                )
                retirement_id = loser
                retirement_reason = f"contradiction:{action}"
                resolution = ResolutionState.RETIREMENT_PENDING
                if self._retire_fn is None:
                    action = "retirement_unavailable"
                else:
                    try:
                        self._retire_fn(loser, retirement_reason)
                    except Exception:
                        logger.warning("Contradiction retire failed for %s", loser, exc_info=True)
                        action = "retirement_failed"
                    else:
                        resolution = ResolutionState.AUTO_RESOLVED

            contradiction = Contradiction(
                existing_id=str(entry.id), new_id=new_id,
                topic=topic, similarity=sim,
                resolution=resolution, action=action,
                retirement_id=retirement_id, retirement_reason=retirement_reason,
            )
            results.append(contradiction)
            self._contradictions.append(contradiction)

        if results:
            self._notify_change()
        return results

    @property
    def all_contradictions(self) -> list[Contradiction]:
        return list(self._contradictions)

    def _get_tier(self, memory_id: str) -> str:
        if self._gravity is None:
            return "gas"
        meta = self._gravity.get(memory_id)
        return meta.tier if meta else "gas"

    def _get_confidence(self, memory_id: str) -> float:
        if self._confidence is None:
            return 0.5
        return self._confidence.get_confidence(memory_id)


_SIM_STOP = {"the", "a", "an", "is", "was", "are", "am", "my", "and", "i", "to",
             "of", "in", "it", "he", "she", "they", "we", "you", "with", "that",
             "this", "for", "on", "me", "his", "her", "their", "at", "but", "or",
             "as", "be", "been", "has", "have", "had", "do", "does", "did"}


def _salient_tokens(text: str) -> tuple[set[str], set[str]]:
    """(proper-noun set, content-word set) — lowercased, stopwords removed."""
    import re
    toks = re.findall(r"[A-Za-z][A-Za-z']*", text or "")
    proper = {t.lower() for t in toks
              if t[:1].isupper() and len(t) >= 3 and t.lower() not in _SIM_STOP}
    content = {t.lower() for t in toks
               if len(t) >= 4 and t.lower() not in _SIM_STOP}
    return proper, content


def _keyword_similarity(a: str, b: str) -> float:
    """Same-subject-aware similarity. Two memories sharing a salient PROPER NOUN (a
    person/entity name) are treated as same-subject (0.9) even when worded very
    differently — 'Jordan is my girlfriend' vs 'Jordan is my ex' share little by raw word
    overlap but ARE about the same person (the brittle Jaccard-only check missed this,
    the Jordan bug). Otherwise fall back to content-word Jaccard."""
    if not a or not b:
        return 0.0
    pa, ca = _salient_tokens(a)
    pb, cb = _salient_tokens(b)
    if pa & pb:                       # shared name/entity → same subject
        return 0.9
    if not ca or not cb:
        wa, wb = set(a.lower().split()), set(b.lower().split())
        if not wa or not wb:
            return 0.0
        return len(wa & wb) / len(wa | wb)
    return len(ca & cb) / len(ca | cb)


def _keyword_negation(a: str, b: str) -> bool:
    """Opposing-state detection. Adds the relationship/status/life-event pairs the
    Jordan-supersession class needs (girlfriend<->ex, together<->apart, alive<->dead)
    on top of the generic logical opposites. Each pair requires one word in EACH
    memory, so it stays PRECISE — it won't fire on unrelated same-person facts (e.g.
    'Jordan lives in Hawaii' is not contradicted by a breakup), bounding over-retirement."""
    negations = {
        ("yes", "no"), ("true", "false"), ("good", "bad"),
        ("increase", "decrease"), ("up", "down"), ("positive", "negative"),
        ("safe", "unsafe"), ("correct", "incorrect"), ("valid", "invalid"),
        # relationship / status / life changes (the Jordan class)
        ("girlfriend", "ex"), ("boyfriend", "ex"), ("partner", "ex"),
        ("together", "apart"), ("dating", "single"), ("married", "divorced"),
        ("alive", "dead"), ("employed", "unemployed"), ("started", "ended"),
        ("ongoing", "over"), ("friends", "enemies"),
    }
    wa = set((a or "").lower().split())
    wb = set((b or "").lower().split())
    for pos, neg in negations:
        if (pos in wa and neg in wb) or (neg in wa and pos in wb):
            return True
    return False
