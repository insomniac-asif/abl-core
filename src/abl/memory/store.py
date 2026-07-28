"""MemoryStore — facade combining structured and vector storage."""

from __future__ import annotations

import logging
from typing import Any
from uuid import UUID, uuid4

from abl.memory.types import MemoryEntry
from abl.memory.structured import StructuredStore
from abl.memory.vector import VectorStore

logger = logging.getLogger(__name__)


class MemoryStore:
    """Unified memory interface backed by SQLite + ChromaDB.

    AD-304: Memories are organized spatially via palace_room / shelf
    metadata. Pass `_classifier` to auto-classify at store-time when
    explicit palace_room is omitted. Room-based retrieval is additive —
    existing search/query methods behave unchanged.
    """

    def __init__(
        self,
        structured: StructuredStore,
        vector: VectorStore,
        *,
        _classifier: Any = None,
    ) -> None:
        self._structured = structured
        self._vector = vector
        self._classifier = _classifier

    def store(
        self,
        content: str,
        memory_type: str,
        tags: list[str] | None = None,
        source: str = "",
        palace_room: str | None = None,
        shelf: str | None = None,
        cross_ref: list[str] | None = None,
    ) -> UUID:
        """Store a memory in both backends. Returns entry UUID.

        palace_room/shelf/cross_ref override classifier output when
        provided. Otherwise the injected classifier (if any) fills
        them; in its absence the fields default to "uncategorized".
        """
        # Dedup guard: identical content already stored → return the existing id
        # instead of inserting a duplicate row + a duplicate vector. This is what
        # let the canonical store accumulate exact-duplicate groups over time.
        try:
            dup = self._structured.find_by_content(content)
            if dup is not None:
                return dup
        except Exception:
            pass

        if palace_room is None and self._classifier is not None:
            try:
                result = self._classifier.classify(content)
                palace_room = result.room
                if shelf is None:
                    shelf = result.shelf
                if cross_ref is None:
                    cross_ref = list(result.cross_ref)
            except Exception:
                logger.exception(
                    "Memory palace classifier failed — defaulting to uncategorized"
                )

        entry = MemoryEntry(
            id=uuid4(),
            content=content,
            memory_type=memory_type,
            tags=tags or [],
            palace_room=palace_room or "uncategorized",
            shelf=shelf or "",
            cross_ref=list(cross_ref or []),
            source=source,
        )
        self._structured.store(entry)
        try:
            self._vector.store(
                entry_id=entry.id,
                content=content,
                metadata={
                    "memory_type": memory_type,
                    "source": source,
                    "palace_room": entry.palace_room,
                    "shelf": entry.shelf,
                },
            )
        except Exception:
            logger.warning(
                "Vector store failed for %s — structured store OK, semantic search degraded",
                entry.id,
            )
        return entry.id

    def query(
        self,
        keyword: str | None = None,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]:
        """Structured query (keyword, type, tags)."""
        return self._structured.query(
            keyword=keyword,
            memory_type=memory_type,
            tags=tags,
            top_k=top_k,
        )

    def search(self, query: str, top_k: int = 5) -> list[MemoryEntry]:
        """Semantic search via vector store, hydrate from structured."""
        results = self._vector.search(query=query, top_k=top_k)
        entries = []
        for entry_id_str, _distance in results:
            entry = self._structured.get(UUID(entry_id_str))
            if entry is not None:
                entries.append(entry)
        return entries

    def search_scored(self, query: str, top_k: int = 5) -> list[tuple[MemoryEntry, float]]:
        """Like search() but KEEPS the vector distance (cosine space: lower = closer).
        Lets callers apply a relevance floor instead of blindly taking nearest-k —
        without a floor, an entity query injects the densest part of the corpus
        regardless of relevance (the wrong-person/'Alice' recall class)."""
        results = self._vector.search(query=query, top_k=top_k)
        out: list[tuple[MemoryEntry, float]] = []
        for entry_id_str, distance in results:
            entry = self._structured.get(UUID(entry_id_str))
            if entry is not None:
                out.append((entry, distance))
        return out

    def retrieve_by_room(
        self,
        room: str,
        query: str = "",
        limit: int = 10,
    ) -> list[MemoryEntry]:
        """AD-304 room-scoped retrieval.

        Returns memories whose palace_room == room OR whose cross_ref
        contains room. Optional `query` narrows by content keyword.
        Falls back to global semantic search when the room has zero
        matches (so the caller never hits an empty hole).
        """
        results = self._structured.query_by_room(
            room=room,
            keyword=query or None,
            top_k=limit,
        )
        if results:
            return results
        logger.info(
            "No memories in palace_room=%r; falling back to global search", room
        )
        if query:
            return self.search(query=query, top_k=limit)
        return self.get_recent(n=limit)

    def query_by_room(
        self,
        room: str,
        keyword: str | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]:
        """Thin facade over the structured store's room query.

        Dream's palace walk calls ``memory_store.query_by_room(room,
        top_k=...)`` directly (raw room enumeration, including the
        UNCATEGORIZED bucket) — unlike ``retrieve_by_room`` it does NOT
        fall back to global search, so an empty room reads as empty
        (which is exactly what the walk wants to count). Signature
        mirrors ``StructuredStore.query_by_room``.
        """
        return self._structured.query_by_room(
            room=room,
            keyword=keyword,
            top_k=top_k,
        )

    def update_palace_room(
        self,
        entry_id: UUID,
        room: str,
        shelf: str = "",
        cross_ref: list[str] | None = None,
    ) -> bool:
        """Reassign spatial metadata (used by Dream palace walk)."""
        ok = self._structured.update_palace_room(
            entry_id=entry_id,
            room=room,
            shelf=shelf,
            cross_ref=cross_ref,
        )
        if ok:
            try:
                self._vector.update_metadata(entry_id, {
                    "palace_room": room,
                    "shelf": shelf,
                })
            except Exception:
                logger.warning("ChromaDB metadata sync failed for %s — SQL is authoritative", entry_id)
        return ok

    def get_recent(self, n: int = 20) -> list[MemoryEntry]:
        """Return the N most recent memory entries, ordered by recency."""
        return self._structured.query(top_k=n)

    def update_content(self, entry_id: UUID, content: str) -> bool:
        """Edit a memory's CONTENT in place — preserves id, created_at, tags, room,
        shelf (provenance intact), and re-embeds so semantic search matches the new
        text. SQL content is authoritative; a failed re-embed only degrades semantic
        matching, never the stored/displayed text. Returns True if the row existed."""
        entry = self._structured.get(entry_id)
        if entry is None:
            return False
        ok = self._structured.update_content(entry_id, content)
        if ok:
            try:
                self._vector.delete(entry_id)
                self._vector.store(
                    entry_id=entry_id,
                    content=content,
                    metadata={
                        "memory_type": getattr(entry, "memory_type", ""),
                        "source": getattr(entry, "source", "") or "",
                        "palace_room": getattr(entry, "palace_room", "uncategorized"),
                        "shelf": getattr(entry, "shelf", ""),
                    },
                )
            except Exception:
                logger.warning(
                    "Vector re-embed failed for %s — SQL content is authoritative, "
                    "semantic search degraded until next reembed", entry_id)
        return ok

    def add_tag(self, entry_id: UUID, tag: str) -> bool:
        """Add a tag to an entry in structured store."""
        return self._structured.add_tag(entry_id, tag)

    def delete(self, entry_id: UUID) -> bool:
        """Delete from both backends."""
        self._vector.delete(entry_id)
        return self._structured.delete(entry_id)

    def close(self) -> None:
        """Close structured store connection."""
        self._structured.close()
