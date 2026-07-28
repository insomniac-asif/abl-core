"""Relationship extractor — extract personal context from transcripts.

v0.13 patch — fix #2: transcript ingestion missed personal relationships.

Scans transcript text for mentions of known people and extracts
relationship context as personal_context memories. Uses the operator
profile's key_people list for targeted extraction.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

logger = logging.getLogger(__name__)

# Relationship keywords that indicate personal context worth storing
_RELATIONSHIP_SIGNALS = [
    "love", "miss", "care about", "close to", "trust",
    "friend", "relationship", "dating", "broke up", "reconnect",
    "sister", "brother", "mother", "father", "family",
    "birthday", "anniversary", "zodiac", "sign",
    "personality", "attachment", "emotional",
]


@dataclass
class ExtractedRelationship:
    """A relationship mention extracted from transcript text."""
    person: str
    context: str  # surrounding text (up to 500 chars)
    source: str = ""
    confidence: float = 0.8


def load_known_people(profile_path: Path | None = None) -> dict[str, list[str]]:
    """Load known people and their keywords from operator profile."""
    try:
        import yaml
        profile_path = profile_path or Path("config/operator-profile.yaml")
        if not profile_path.exists():
            return {}
        raw = yaml.safe_load(profile_path.read_text()) or {}
        people = {}
        for person in raw.get("operator", {}).get("key_people", []):
            if isinstance(person, dict) and person.get("name"):
                name = person["name"].lower()
                keywords = [name]
                if person.get("aliases"):
                    keywords.extend(a.lower() for a in person["aliases"])
                people[name] = keywords
        return people
    except Exception:
        return {}


def extract_relationships(
    text: str,
    known_people: dict[str, list[str]] | None = None,
    source: str = "",
    chunk_radius: int = 250,
) -> list[ExtractedRelationship]:
    """Extract relationship mentions from transcript text.

    For each known person mentioned alongside relationship signals,
    extracts surrounding context as a relationship entry.
    """
    if not text:
        return []

    if known_people is None:
        known_people = load_known_people()

    text_lower = text.lower()
    results: list[ExtractedRelationship] = []
    seen: set[str] = set()

    for person, keywords in known_people.items():
        for keyword in keywords:
            for match in re.finditer(re.escape(keyword), text_lower):
                pos = match.start()
                # Extract surrounding context
                start = max(0, pos - chunk_radius)
                end = min(len(text), pos + chunk_radius)
                context = text[start:end].strip()

                # Check for relationship signals nearby
                context_lower = context.lower()
                has_signal = any(sig in context_lower for sig in _RELATIONSHIP_SIGNALS)

                # Deduplicate by person + position bucket
                bucket = f"{person}:{pos // 500}"
                if bucket in seen:
                    continue
                seen.add(bucket)

                if has_signal:
                    results.append(ExtractedRelationship(
                        person=person,
                        context=context[:500],
                        source=source,
                        confidence=0.9,
                    ))
                else:
                    # Store mention even without signal, lower confidence
                    results.append(ExtractedRelationship(
                        person=person,
                        context=context[:500],
                        source=source,
                        confidence=0.5,
                    ))

    return results
