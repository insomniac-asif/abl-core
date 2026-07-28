"""v0.13 S0 — Memory retrieval fix: entity extraction + user message injection.

Tests for query-aware memory retrieval that ensures agents can answer
personal questions like "who is Alice to me?" instead of saying
"I don't have that information."

Run with: pytest tests/test_v013_memory_retrieval.py -v
"""

from __future__ import annotations

from datetime import datetime, timezone
from uuid import uuid4

import pytest

from abl.memory.retrieval import (
    build_augmented_user_message,
    extract_entities,
    query_aware_retrieval,
)
from abl.memory.types import MemoryEntry


# ── Fixtures ──────────────────────────────────────────────────────────────


def _mem(content: str, memory_type: str = "personal_context") -> MemoryEntry:
    return MemoryEntry(
        id=uuid4(),
        content=content,
        memory_type=memory_type,
        tags=[],
        created_at=datetime.now(timezone.utc),
    )


class FakeMemoryStore:
    """In-memory store that supports keyword search for testing."""

    def __init__(self, entries: list[MemoryEntry]) -> None:
        self._entries = entries

    def query(
        self,
        keyword: str | None = None,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]:
        results = []
        for e in self._entries:
            if keyword and keyword.lower() not in e.content.lower():
                continue
            if memory_type and e.memory_type != memory_type:
                continue
            results.append(e)
        return results[:top_k]


# ── Entity Extraction ─────────────────────────────────────────────────────


def test_extract_known_entity_maria():
    """Extracts 'alice' from a question about Alice."""
    entities = extract_entities("who is Alice to me?")
    assert "alice" in entities


def test_extract_known_entity_jay():
    """Extracts 'jay' from a question about Jay."""
    entities = extract_entities("what do you know about Jay?")
    assert "jay" in entities


def test_extract_multiple_entities():
    """Extracts multiple known entities from one message."""
    entities = extract_entities("Tell me about Alice and Jay")
    assert "alice" in entities
    assert "jay" in entities


def test_extract_zodiac_entities():
    """Extracts zodiac-related entities."""
    entities = extract_entities("what's my zodiac sign? am I a taurus?")
    assert "zodiac" in entities
    assert "taurus" in entities


def test_extract_project_entities():
    """Extracts project names."""
    entities = extract_entities("what is ABL building with MiroFish?")
    assert "abl" in entities
    assert "mirofish" in entities


def test_extract_capitalized_proper_noun():
    """Extracts capitalized words mid-sentence as potential entities."""
    entities = extract_entities("I talked to Sandra yesterday about the project")
    assert "sandra" in entities


def test_extract_no_entities_returns_empty():
    """Returns empty list for messages with no recognizable entities."""
    entities = extract_entities("hello how are you")
    assert entities == []


def test_extract_ignores_common_words():
    """Does not extract common words like 'The', 'What', 'How'."""
    entities = extract_entities("What does The system do?")
    assert "what" not in entities
    assert "the" not in entities


# ── Query-Aware Retrieval ─────────────────────────────────────────────────


def test_retrieval_finds_maria_memories():
    """Retrieval returns memories containing 'alice' when asked about Alice."""
    store = FakeMemoryStore([
        _mem("Alice is someone the operator has known for 6 years"),
        _mem("ABL v0.12 build plan completed"),
        _mem("Alice has a Cancer Sun, matching the operator's Cancer Moon"),
    ])
    results = query_aware_retrieval("who is Alice to me?", store)
    assert len(results) == 2
    assert all("alice" in r.content.lower() for r in results)


def test_retrieval_excludes_irrelevant():
    """Retrieval does not return memories unrelated to the query."""
    store = FakeMemoryStore([
        _mem("DDR5 RAM upgrade needed for v0.7"),
        _mem("Python 3.13 async improvements"),
    ])
    results = query_aware_retrieval("who is Alice to me?", store)
    assert len(results) == 0


def test_retrieval_multiple_entities():
    """Retrieval searches for each extracted entity separately."""
    store = FakeMemoryStore([
        _mem("Alice and the operator discussed Evangelion parallels"),
        _mem("Jay reconnected with the operator on March 31"),
        _mem("ABL v0.12 sealed with 4956 tests"),
    ])
    results = query_aware_retrieval("Tell me about Alice and Jay", store)
    assert len(results) == 2


def test_retrieval_deduplicates():
    """Same memory matching multiple entities is not returned twice."""
    shared_mem = _mem("Alice and Jay both attended the gathering with the operator")
    store = FakeMemoryStore([shared_mem])
    results = query_aware_retrieval("Tell me about Alice and Jay", store)
    assert len(results) == 1


def test_retrieval_respects_max_results():
    """Retrieval caps at max_results."""
    store = FakeMemoryStore([
        _mem(f"Alice memory {i}") for i in range(20)
    ])
    results = query_aware_retrieval("who is Alice?", store, max_results=3)
    assert len(results) == 3


def test_retrieval_fallback_no_entities():
    """Falls back to full message search when no entities extracted."""
    store = FakeMemoryStore([
        _mem("hello world greeting test"),
    ])
    results = query_aware_retrieval("hello", store)
    assert len(results) == 1


# ── Augmented User Message ────────────────────────────────────────────────


def test_augmented_message_contains_memory():
    """Augmented message includes memory content before the user question."""
    memories = [_mem("Alice is a 6-year relationship")]
    result = build_augmented_user_message("who is Alice?", memories)
    assert "Alice is a 6-year relationship" in result
    assert "who is Alice?" in result
    assert "YOUR knowledge" in result


def test_augmented_message_no_memories_passthrough():
    """With no memories, returns the original message unchanged."""
    result = build_augmented_user_message("hello", [])
    assert result == "hello"


def test_augmented_message_truncates_long_memories():
    """Very long memory content is truncated to 500 chars."""
    long_content = "x" * 1000
    memories = [_mem(long_content)]
    result = build_augmented_user_message("test", memories)
    assert long_content not in result
    assert "x" * 500 in result


def test_augmented_message_multiple_memories():
    """Multiple memories are all included."""
    memories = [
        _mem("Memory A about Alice"),
        _mem("Memory B about zodiac"),
    ]
    result = build_augmented_user_message("tell me about myself", memories)
    assert "Memory A about Alice" in result
    assert "Memory B about zodiac" in result
