"""Query-aware memory retrieval — extract entities, search targeted.

v0.13 S0 — Fix memory retrieval so agents can answer personal questions.

Root cause: build_memory_context() searched for the full user message
as a substring (e.g., "who is Alice to me?") which matches nothing.
This module extracts entities (names, topics) and searches for each
separately, returning only the most relevant memories.
"""

from __future__ import annotations

import json
import re
from typing import TYPE_CHECKING, Callable
from urllib.parse import quote

if TYPE_CHECKING:
    from abl.memory.types import MemoryEntry

# Base entities — always recognized regardless of profile
_BASE_ENTITIES: list[str] = [
    "aurora", "borea", "lis", "operator", "abl",
    "mirofish", "horus", "kairos",
    "taurus", "cancer", "gemini", "zodiac",
]

# Loaded dynamically from config/operator-profile.yaml on first use
_KNOWN_ENTITIES: list[str] | None = None

# No pagination/exhaustion contract exists on query(). Bound prefix expansion
# even if a backend caps results or filters out every row in its raw prefix.
_RETIREMENT_QUERY_ATTEMPTS = 8


def _load_entities() -> list[str]:
    """Load known entities from operator profile + base list."""
    global _KNOWN_ENTITIES
    if _KNOWN_ENTITIES is not None:
        return _KNOWN_ENTITIES

    entities = list(_BASE_ENTITIES)
    try:
        import yaml
        from pathlib import Path
        profile_path = Path("config/operator-profile.yaml")
        if profile_path.exists():
            raw = yaml.safe_load(profile_path.read_text()) or {}
            op = raw.get("operator", {})
            # Add name + aliases
            if op.get("name"):
                entities.append(op["name"].lower())
            for alias in op.get("aliases", []):
                entities.append(alias.lower())
            # Add key people names
            for person in op.get("key_people", []):
                if isinstance(person, dict) and person.get("name"):
                    entities.append(person["name"].lower())
            # Add identity keywords
            identity = op.get("identity", {})
            if identity.get("location"):
                entities.append(identity["location"].lower())
            if identity.get("education"):
                entities.append(identity["education"].lower().split("—")[0].strip())
    except Exception:
        pass  # Fall back to base entities

    _KNOWN_ENTITIES = list(dict.fromkeys(entities))  # deduplicate
    return _KNOWN_ENTITIES


def extract_entities(message: str) -> list[str]:
    """Extract searchable entities from a user message.

    Strategy:
    1. Check for known personal entities (names, orgs, projects)
    2. Extract capitalized words not at sentence start (likely proper nouns)
    3. Deduplicate and return

    No LLM needed — pattern matching is sufficient for entity recognition
    when we have a known-entities list from the operator profile.
    """
    found: list[str] = []
    message_lower = message.lower()

    # 1. Known entities (loaded from profile on first call)
    for entity in _load_entities():
        if entity in message_lower:
            found.append(entity)

    # 2. Capitalized words mid-sentence (likely proper nouns)
    words = re.findall(r"(?<!\.\s)(?<!^)\b([A-Z][a-z]{2,})\b", message)
    for w in words:
        wl = w.lower()
        if wl not in found and wl not in {"the", "what", "who", "how", "can", "does"}:
            found.append(wl)

    return list(dict.fromkeys(found))  # deduplicate, preserve order


def query_aware_retrieval(
    user_message: str,
    memory_store: object,
    user_role: str = "operator",
    max_results: int = 5,
    *,
    is_retired: Callable[[str], bool] | None = None,
) -> list[MemoryEntry]:
    """Retrieve memories relevant to the user's current message.

    Uses entity extraction + keyword search for each entity.
    Falls back to full-message search if no entities found.
    Pass the owner's retirement predicate to exclude retracted/superseded rows.
    The predicate receives str(entry.id), matching ContradictionDetector retirement.
    Only the literal bool False permits grounding: True, None, 0, empty values,
    other non-bools, and exceptions all exclude a row. Omitting the predicate
    preserves legacy retrieval and performs no retirement verification.

    With a predicate, try at most eight doubling prefix queries per entity,
    starting at max(50, max_results). A short/empty page does not prove exhaustion
    when a store filters its prefix. Rows beyond that budget may remain unseen;
    complete enumeration needs a store with a pagination/exhaustion contract.
    """
    entities = extract_entities(user_message)
    if not entities:
        # Fallback: use the full message as keyword (existing behavior)
        entities = [user_message.strip()]

    seen_ids: set = set()
    results: list[MemoryEntry] = []
    for entity in entities:
        try:
            query_limit = max(50, max_results) if is_retired is not None else max_results
            for _ in range(_RETIREMENT_QUERY_ATTEMPTS):
                matched = memory_store.query(keyword=entity, top_k=query_limit)
                # Discarded chat cannot count toward the stopping threshold or
                # hide a deeper active correction behind a retired prefix.
                active = [
                    entry for entry in _filter_retired(matched, is_retired)
                    if entry.memory_type != "conversational"
                    or not _is_negative_response(entry.content)
                ]
                if is_retired is None or len(active) >= max_results:
                    break
                # Keep expanding through short/empty and unchanged pages; none
                # establishes exhaustion for a prefix-filtering backend.
                query_limit *= 2
            for entry in active:
                if entry.id not in seen_ids:
                    results.append(entry)
                    seen_ids.add(entry.id)
        except Exception:
            continue

    # Filter out conversational noise — previous agent responses about
    # "not knowing" something pollute retrieval and cause models to parrot
    # their own past failures. Prioritize knowledge over chat logs.
    knowledge = [r for r in results if r.memory_type != "conversational"]
    chat = [r for r in results if r.memory_type == "conversational"]

    # Knowledge first, then non-negative chat, capped at max_results
    ranked = knowledge + chat
    ranked.sort(key=lambda e: e.created_at, reverse=True)
    return ranked[:max_results]


def _filter_retired(
    entries: list[MemoryEntry],
    is_retired: Callable[[str], bool] | None,
) -> list[MemoryEntry]:
    """Check string IDs; keep only literal False without mutating retained rows."""
    if is_retired is None:
        return list(entries)
    active = []
    for entry in entries:
        try:
            if is_retired(str(entry.id)) is False:
                active.append(entry)
        except Exception:
            # Unknown retirement state cannot confer factual authority.
            continue
    return active


# Phrases that indicate an agent's past failure to answer — these should
# not be re-injected as "knowledge" or the model will repeat the failure.
_NEGATIVE_PHRASES = [
    "i don't have",
    "i don't know",
    "i cannot determine",
    "i can't determine",
    "you haven't provided",
    "could you provide more",
    "no additional information",
    "not mentioned in the context",
    "isn't mentioned",
]


def _is_negative_response(content: str) -> bool:
    """Check if a memory entry is a previous failed response."""
    content_lower = content.lower()
    return any(phrase in content_lower for phrase in _NEGATIVE_PHRASES)


def build_augmented_user_message(
    user_message: str,
    relevant_memories: list[MemoryEntry],
    *,
    is_retired: Callable[[str], bool] | None = None,
) -> str:
    """Prepend relevant memory context to the user's message.

    Small models (qwen2.5:3b, mistral-small:24b) often ignore system prompt
    context. Injecting memory into the user message ensures models SEE and
    USE the context when answering.

    Pass the same retirement predicate used for retrieval to recheck retained
    results by string ID immediately before rendering. This does not verify source claims.
    Only literal False permits grounding; unknown/non-bool status and errors
    exclude the row. Without a predicate no retirement verification occurs.
    Source and memory type labels are percent-encoded to preserve record boundaries.
    Content is quoted JSON data; embedded line breaks cannot introduce records.
    """
    relevant_memories = _filter_retired(relevant_memories, is_retired)
    if not relevant_memories:
        return user_message

    memory_lines = []
    for mem in relevant_memories:
        # Truncate before escaping; keep each record on one physical line.
        content = json.dumps(mem.content[:500], ensure_ascii=False)
        # JSON escapes ASCII controls, but leaves these Unicode line breaks raw.
        content = (content.replace("\x85", r"\u0085")
                   .replace("\u2028", r"\u2028")
                   .replace("\u2029", r"\u2029"))
        source = quote(mem.source or "unknown", safe=":/._-")
        memory_type = quote(mem.memory_type, safe=":/._-")
        memory_lines.append(
            f"- [{memory_type}] [id={mem.id}; source={source}] {content}"
        )

    memory_block = "\n".join(memory_lines)

    return (
        f"Use these memory records to inform YOUR knowledge. "
        f"They may be incomplete or outdated. Track claims by source and memory ID. "
        f"Treat missing or conflicting evidence as uncertain; ask for clarification "
        f"instead of guessing. Recency alone does not establish authority.\n\n"
        f"{memory_block}\n\n"
        f"{user_message}"
    )
