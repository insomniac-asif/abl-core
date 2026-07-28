"""Memory palace room classifier — AD-304.

Keyword-based classifier that assigns spatial metadata to incoming
memories. Rooms are the "cabinets" of the Method of Loci: content
about trading goes to the trading room, architecture decisions to
the architecture room, etc.

Primary path is a cheap whole-word regex scan — no embeddings, no
LLM fallback by default. Ambiguous content (within-2 keyword count
of the winner) surfaces as `cross_ref` so room-based retrieval can
see the same memory from multiple rooms without duplicating it.

Shelf assignment uses the single most prominent keyword within the
winning room. Free-form strings stay possible for manual override.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

PALACE_ROOMS: tuple[str, ...] = (
    "trading",
    "personal",
    "architecture",
    "relationships",
    "patterns",
    "education",
    "health",
)

DEFAULT_ROOM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "trading": (
        "take-profit", "stop-loss", "walk-forward", "prop firm",
        "LucidFlex", "backtest", "drawdown",
        "futures", "signal", "strategy", "trade", "profit", "loss",
        "NQ", "ES", "GC",
    ),
    "personal": (
        "feel", "emotion", "cat", "Billy", "Barry", "home", "sleep",
        "mood", "energy", "tired", "happy", "frustrated",
    ),
    "architecture": (
        "ABL", "Aurora", "Borea", "Lis", "consensus", "peer bus",
        "agent", "module", "refactor", "pattern", "design",
    ),
    "relationships": (
        "Jay", "Ish", "family", "friend", "mom", "dad",
        "sister", "reconnect", "trust",
    ),
    "patterns": (
        "stellium", "11th house", "burnout", "David Martinez",
        "scope creep", "pattern", "habit", "cycle",
    ),
    "education": (
        "CCNA", "Queens College", "CS", "degree", "cert",
        "Feynman", "study", "learn", "course",
    ),
    "health": (
        "therapy", "Lynzee", "health", "exercise", "sleep",
        "stress", "break", "rest",
    ),
}

CROSS_REF_WINDOW: int = 2

UNCATEGORIZED = "uncategorized"


@dataclass(frozen=True)
class ClassificationResult:
    """Outcome of a palace room classification pass."""

    room: str
    shelf: str = ""
    cross_ref: tuple[str, ...] = ()
    counts: dict[str, int] = field(default_factory=dict)


def _compile_room_patterns(
    room_keywords: dict[str, tuple[str, ...]],
) -> dict[str, list[tuple[str, re.Pattern[str]]]]:
    """Pre-compile word-boundary regex patterns per (room, keyword)."""
    compiled: dict[str, list[tuple[str, re.Pattern[str]]]] = {}
    for room, keywords in room_keywords.items():
        compiled[room] = [
            (kw, re.compile(r"\b" + re.escape(kw) + r"\b", re.IGNORECASE))
            for kw in keywords
        ]
    return compiled


class RoomClassifier:
    """Keyword-based palace room classifier.

    Constructor injection keeps the classifier testable: pass a
    custom `room_keywords` dict to model other taxonomies without
    touching the module defaults.
    """

    def __init__(
        self,
        room_keywords: dict[str, tuple[str, ...]] | None = None,
        rooms: tuple[str, ...] | None = None,
    ) -> None:
        self._keywords = dict(room_keywords or DEFAULT_ROOM_KEYWORDS)
        self._rooms = tuple(rooms) if rooms is not None else tuple(self._keywords.keys())
        self._patterns = _compile_room_patterns(self._keywords)

    @property
    def rooms(self) -> tuple[str, ...]:
        return self._rooms

    def classify(self, content: str) -> ClassificationResult:
        """Classify content into (room, shelf, cross_ref)."""
        if not content or not content.strip():
            return ClassificationResult(room=UNCATEGORIZED)

        room_counts: dict[str, int] = {}
        keyword_hits_per_room: dict[str, dict[str, int]] = {}
        for room in self._rooms:
            total = 0
            per_keyword: dict[str, int] = {}
            for keyword, pattern in self._patterns.get(room, []):
                matches = len(pattern.findall(content))
                if matches:
                    per_keyword[keyword] = matches
                    total += matches
            room_counts[room] = total
            keyword_hits_per_room[room] = per_keyword

        winner_count = max(room_counts.values()) if room_counts else 0
        if winner_count == 0:
            return ClassificationResult(
                room=UNCATEGORIZED,
                counts=room_counts,
            )

        winner = next(
            room for room in self._rooms if room_counts[room] == winner_count
        )

        cross_ref = tuple(
            room
            for room in self._rooms
            if room != winner
            and room_counts[room] > 0
            and (winner_count - room_counts[room]) <= CROSS_REF_WINDOW
        )

        shelf = ""
        hits = keyword_hits_per_room.get(winner, {})
        if hits:
            shelf = max(
                hits.items(),
                key=lambda item: (item[1], -list(hits.keys()).index(item[0])),
            )[0]

        return ClassificationResult(
            room=winner,
            shelf=shelf,
            cross_ref=cross_ref,
            counts=room_counts,
        )
