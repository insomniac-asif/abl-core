"""Batch re-embedding script for memory migration after embedding model swap."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from abl.config import load_config
from abl.memory.embedding import OllamaEmbedder

logger = logging.getLogger(__name__)
from abl.memory.structured import StructuredStore


def reembed_all(
    structured_path: str | None = None,
    chroma_path: str | None = None,
    batch_size: int = 50,
    _embedder: OllamaEmbedder | None = None,
) -> dict:
    """Re-embed all memories from structured store into a fresh ChromaDB collection.

    Returns a summary dict with counts.
    """
    import chromadb

    config = load_config()

    if structured_path is None:
        root = Path.cwd()
        structured_path = str(root / config.system.memory_dir / "memory.sqlite")
    if chroma_path is None:
        root = Path.cwd()
        chroma_path = str(root / config.system.memory_dir / "chroma")

    embedder = _embedder or OllamaEmbedder(
        model=config.ollama.embedding_model or "qwen3-embedding:0.6b",
        base_url=(config.ollama.embedding_base_url
                  or config.ollama.base_url),
        fallback_base_url=config.ollama.base_url,
    )

    dims = embedder.dimensions()
    logger.info("Embedding model: %s, dimensions: %s", embedder.model, dims)

    store = StructuredStore(structured_path)
    try:
        entries = store.query(top_k=100_000)
    finally:
        store.close()

    if not entries:
        logger.info("No memories to re-embed")
        return {"total": 0, "embedded": 0, "failed": 0}

    logger.info("Found %d memories to re-embed", len(entries))

    client = chromadb.PersistentClient(path=chroma_path)
    try:
        client.delete_collection("abl_memories")
    except Exception:
        pass
    collection = client.get_or_create_collection(
        name="abl_memories",
        metadata={"hnsw:space": "cosine"},
        embedding_function=embedder,
    )

    embedded = 0
    failed = 0
    for i in range(0, len(entries), batch_size):
        batch = entries[i : i + batch_size]
        ids = [str(e.id) for e in batch]
        docs = [e.content for e in batch]
        metadatas = []
        for e in batch:
            meta: dict = {"memory_type": e.memory_type}
            if hasattr(e, "palace_room") and e.palace_room:
                meta["palace_room"] = e.palace_room
            if hasattr(e, "shelf") and e.shelf:
                meta["shelf"] = e.shelf
            metadatas.append(meta)
        try:
            collection.add(ids=ids, documents=docs, metadatas=metadatas)
            embedded += len(batch)
            logger.info("Batch %d-%d embedded (%d/%d)", i, i + len(batch), embedded, len(entries))
        except Exception:
            logger.exception("Batch %d-%d failed", i, i + len(batch))
            failed += len(batch)

    summary = {"total": len(entries), "embedded": embedded, "failed": failed}
    logger.info("Re-embedding complete: %s", summary)
    return summary


if __name__ == "__main__":
    result = reembed_all()
    if result["failed"] > 0:
        sys.exit(1)
