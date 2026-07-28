"""VectorStore — ChromaDB-backed semantic search for memories."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Callable

from uuid import UUID

if TYPE_CHECKING:
    import chromadb


class VectorStore:
    """ChromaDB backend for semantic memory search."""

    def __init__(
        self,
        client: Any | None = None,
        collection_name: str = "abl_memories",
        embedding_function: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        if client is None:
            import chromadb
            client = chromadb.Client()  # Ephemeral in-memory
        self._client = client
        kwargs: dict[str, Any] = {
            "name": collection_name,
            "metadata": {"hnsw:space": "cosine"},
        }
        if embedding_function is not None:
            kwargs["embedding_function"] = embedding_function
        self._collection = client.get_or_create_collection(**kwargs)
        self._embedding_function = embedding_function

    def store(self, entry_id: UUID, content: str, metadata: dict | None = None) -> None:
        """Add content to the vector collection."""
        add_kwargs: dict = {
            "ids": [str(entry_id)],
            "documents": [content],
        }
        if metadata:
            add_kwargs["metadatas"] = [metadata]
        self._collection.add(**add_kwargs)

    def search(
        self,
        query: str,
        top_k: int = 5,
        where: dict | None = None,
    ) -> list[tuple[str, float]]:
        """Semantic search. Returns list of (id, distance) pairs."""
        kwargs: dict = {
            "query_texts": [query],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        results = self._collection.query(**kwargs)
        ids = results["ids"][0] if results["ids"] else []
        distances = results["distances"][0] if results.get("distances") else [0.0] * len(ids)
        return list(zip(ids, distances))

    def update_metadata(self, entry_id: UUID, metadata: dict) -> None:
        """Update metadata for an existing entry (fail-open on missing ID)."""
        try:
            self._collection.update(ids=[str(entry_id)], metadatas=[metadata])
        except Exception:
            pass

    def delete(self, entry_id: UUID) -> None:
        """Remove an entry from the collection."""
        self._collection.delete(ids=[str(entry_id)])
