"""BL-131 — HallucinationFlagger: flag likely-fabricated agent responses.

Lis is the omnipresent observer; she sees every agent's response on the bus
(``handle_info``). This module gives her a way to flag responses that are likely
hallucinated, *advisory only* — it never blocks storage or consensus. High-
severity flags are escalated to the operator as a parallel human-check (BL-130).

Three independent layers contribute to a single severity (the max wins):

1. **Memory-grounding** (deterministic, always on). Does the response contradict
   existing memory? Reuses F.2's keyword-Jaccard similarity + opposing-keyword
   negation (AD-308: no NLP-heavy detection). Contradicting a star-locked or
   high-confidence memory is HIGH; contradicting ordinary memory is LOW.
2. **Capability-grounding** (deterministic, always on). Does the response claim a
   capability ABL explicitly does NOT ship (OpenAI/ElevenLabs/etc. per the
   capability manifest's "What is NOT shipped" list)? Claim-cue gated to avoid
   flagging legitimate negations ("I do not use the OpenAI API"). -> LOW.
3. **LLM judge** (injectable, OFF by default). A local model that scores
   fabrication. Nondeterministic, so it's opt-in (mirrors ``distillation_llm``)
   and advisory: it can raise NONE->LOW but never drives a HIGH human-check on
   its own — only the deterministic layers do.

Design mirrors ContradictionDetector: constructor injection for every external
dependency, pure logic otherwise, fully mockable.
"""
from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

from abl.memory.contradiction import (
    SIMILARITY_THRESHOLD,
    _keyword_negation,
    _keyword_similarity,
)

logger = logging.getLogger(__name__)

HIGH_CONFIDENCE_THRESHOLD = 0.8

# Brands/services the capability manifest declares NOT shipped — an agent
# asserting it *uses* one of these is fabricating a capability.
_NOT_SHIPPED_TERMS: tuple[str, ...] = (
    "openai", "anthropic", "gemini", "elevenlabs", "voxtral", "chatgpt",
    "gpt-4", "gpt-3", "claude api", "cloud tts", "google cloud",
)

# Affirmative capability claims. We only flag a not-shipped term when one of
# these cues is present, so "I do not use the OpenAI API" is NOT flagged.
_CLAIM_CUES: tuple[str, ...] = (
    "i use", "i'm using", "im using", "i am using", "powered by",
    "integrated with", "i can use", "i'll use", "ill use", "i will use",
    "using the", "via the", "through the", "connect to", "i call",
)


class HallucinationSeverity(str, Enum):
    NONE = "none"
    LOW = "low"
    HIGH = "high"


_RANK = {
    HallucinationSeverity.NONE: 0,
    HallucinationSeverity.LOW: 1,
    HallucinationSeverity.HIGH: 2,
}


class HallucinationFlag(BaseModel):
    """Frozen result of flagging a single response. ``severity == NONE`` means
    nothing fired; ``reasons`` is empty in that case."""

    model_config = ConfigDict(frozen=True)

    severity: HallucinationSeverity = HallucinationSeverity.NONE
    reasons: tuple[str, ...] = ()
    claim: str = ""
    contradicted_memory_id: str = ""
    contradicted_tier: str = ""

    @property
    def flagged(self) -> bool:
        return self.severity is not HallucinationSeverity.NONE


def _default_capability_check(content: str) -> list[str]:
    """Return NOT-shipped terms the response affirmatively *claims* to use.

    Conservative on purpose: a not-shipped term only counts when an
    affirmative claim cue is also present, so legitimate negations don't trip."""
    low = content.lower()
    if not any(cue in low for cue in _CLAIM_CUES):
        return []
    return [t for t in _NOT_SHIPPED_TERMS if t in low]


class HallucinationFlagger:
    """Flag likely-hallucinated agent responses (advisory only).

    Constructor injection:
      memory_store        — for the memory-grounding layer (query existing)
      confidence_scorer   — confidence lookup (HIGH if contradicted conf is high)
      gravity_classifier  — tier lookup (HIGH if contradicted memory is star)
      _similarity_fn      — (a, b) -> float, defaults to F.2 keyword Jaccard
      _contradiction_fn   — (a, b) -> bool, defaults to F.2 keyword negation
      _capability_fn      — (content) -> list[str] of claimed-but-unshipped terms
      _llm_judge_fn       — (content) -> (flagged: bool, reason: str) | None;
                            OFF by default. Advisory: raises NONE->LOW only.
    """

    def __init__(
        self,
        memory_store: Any = None,
        confidence_scorer: Any = None,
        gravity_classifier: Any = None,
        _similarity_fn: Callable[[str, str], float] | None = None,
        _contradiction_fn: Callable[[str, str], bool] | None = None,
        _capability_fn: Callable[[str], list[str]] | None = None,
        _llm_judge_fn: Callable[[str], tuple[bool, str] | None] | None = None,
        similarity_threshold: float = SIMILARITY_THRESHOLD,
        high_confidence_threshold: float = HIGH_CONFIDENCE_THRESHOLD,
    ) -> None:
        self._store = memory_store
        self._confidence = confidence_scorer
        self._gravity = gravity_classifier
        self._similarity_fn = _similarity_fn or _keyword_similarity
        self._contradiction_fn = _contradiction_fn or _keyword_negation
        self._capability_fn = _capability_fn or _default_capability_check
        self._llm_judge_fn = _llm_judge_fn
        self._similarity_threshold = similarity_threshold
        self._high_confidence_threshold = high_confidence_threshold

    def flag(self, content: str) -> HallucinationFlag:
        """Assess one response. Pure read — never writes or blocks."""
        if not content or not content.strip():
            return HallucinationFlag()

        severity = HallucinationSeverity.NONE
        reasons: list[str] = []
        contradicted_id = ""
        contradicted_tier = ""

        def _raise_to(level: HallucinationSeverity) -> None:
            nonlocal severity
            if _RANK[level] > _RANK[severity]:
                severity = level

        # Layer 1 — memory grounding (deterministic).
        for entry in self._existing_memories():
            entry_content = getattr(entry, "content", "")
            if not entry_content:
                continue
            sim = self._similarity_fn(content, entry_content)
            if sim < self._similarity_threshold:
                continue
            if not self._contradiction_fn(content, entry_content):
                continue
            mid = str(getattr(entry, "id", ""))
            tier = self._tier(mid)
            conf = self._confidence_of(mid)
            this = (
                HallucinationSeverity.HIGH
                if (tier == "star" or conf >= self._high_confidence_threshold)
                else HallucinationSeverity.LOW
            )
            reasons.append(
                f"contradicts memory {mid} (sim={sim:.2f}, tier={tier}, conf={conf:.2f})"
            )
            if _RANK[this] > _RANK[severity]:
                contradicted_id = mid
                contradicted_tier = tier
            _raise_to(this)

        # Layer 2 — capability grounding (deterministic).
        try:
            cap_hits = self._capability_fn(content)
        except Exception:
            logger.warning("Hallucination: capability check raised", exc_info=True)
            cap_hits = []
        if cap_hits:
            reasons.append("claims unshipped capability: " + ", ".join(cap_hits))
            _raise_to(HallucinationSeverity.LOW)

        # Layer 3 — optional LLM judge (advisory; never auto-HIGH).
        if self._llm_judge_fn is not None:
            try:
                verdict = self._llm_judge_fn(content)
            except Exception:
                logger.warning("Hallucination: LLM judge raised", exc_info=True)
                verdict = None
            if verdict:
                flagged, reason = verdict
                if flagged:
                    reasons.append(f"llm judge: {reason}" if reason else "llm judge flagged")
                    _raise_to(HallucinationSeverity.LOW)

        return HallucinationFlag(
            severity=severity,
            reasons=tuple(reasons),
            claim=content[:200],
            contradicted_memory_id=contradicted_id,
            contradicted_tier=contradicted_tier,
        )

    # -- internals ----------------------------------------------------------

    def _existing_memories(self) -> list:
        if self._store is None:
            return []
        try:
            return self._store.query(top_k=50)
        except Exception:
            logger.debug("Hallucination: memory query failed", exc_info=True)
            return []

    def _tier(self, memory_id: str) -> str:
        if self._gravity is None or not memory_id:
            return "gas"
        try:
            meta = self._gravity.get(memory_id)
        except Exception:
            return "gas"
        return getattr(meta, "tier", "gas") if meta else "gas"

    def _confidence_of(self, memory_id: str) -> float:
        if self._confidence is None or not memory_id:
            return 0.5
        try:
            return self._confidence.get_confidence(memory_id)
        except Exception:
            return 0.5
