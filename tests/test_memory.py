"""Tests for Memory Layer — Section 01."""

from concurrent.futures import ThreadPoolExecutor
from uuid import uuid4

import pytest

from abl.memory.types import MemoryEntry
from abl.memory.store import MemoryStore
from abl.memory.structured import StructuredStore
from abl.memory.vector import VectorStore


# --- Fixtures ---


@pytest.fixture
def structured():
    store = StructuredStore(db_path=":memory:")
    yield store
    store.close()


@pytest.fixture
def vector(shared_chroma_client):
    return VectorStore(client=shared_chroma_client, collection_name=f"test_{uuid4().hex[:8]}")


@pytest.fixture
def memory_store(structured, vector):
    return MemoryStore(structured=structured, vector=vector)


def _make_entry(**kwargs) -> MemoryEntry:
    defaults = {
        "id": uuid4(),
        "content": "test content",
        "memory_type": "knowledge",
        "tags": [],
    }
    defaults.update(kwargs)
    return MemoryEntry(**defaults)


# --- StructuredStore ---


class TestStructuredStore:
    def test_store_and_get(self, structured):
        entry = _make_entry(content="hello world")
        structured.store(entry)
        result = structured.get(entry.id)
        assert result is not None
        assert result.id == entry.id
        assert result.content == "hello world"

    def test_get_nonexistent(self, structured):
        assert structured.get(uuid4()) is None

    def test_query_by_keyword(self, structured):
        structured.store(_make_entry(content="the sky is blue"))
        structured.store(_make_entry(content="water is wet"))
        results = structured.query(keyword="sky")
        assert len(results) == 1
        assert results[0].content == "the sky is blue"

    def test_query_by_memory_type(self, structured):
        structured.store(_make_entry(content="a", memory_type="knowledge"))
        structured.store(_make_entry(content="b", memory_type="conversation"))
        results = structured.query(memory_type="knowledge")
        assert len(results) == 1
        assert results[0].content == "a"

    def test_query_by_tags(self, structured):
        structured.store(_make_entry(content="tagged", tags=["important"]))
        structured.store(_make_entry(content="untagged", tags=[]))
        results = structured.query(tags=["important"])
        assert len(results) == 1
        assert results[0].content == "tagged"

    def test_query_top_k(self, structured):
        for i in range(10):
            structured.store(_make_entry(content=f"item {i}"))
        results = structured.query(top_k=3)
        assert len(results) == 3

    def test_delete(self, structured):
        entry = _make_entry()
        structured.store(entry)
        assert structured.delete(entry.id) is True
        assert structured.get(entry.id) is None

    def test_delete_nonexistent(self, structured):
        assert structured.delete(uuid4()) is False

    def test_query_from_worker_thread(self, structured):
        """Regression: cross-thread reads must not raise ProgrammingError.

        Odysseus creates the store on the event-loop thread at startup but
        runs sync work (people build, interest suggestions) via
        asyncio.to_thread, so query() executes on a ThreadPoolExecutor worker
        thread. With sqlite3's default check_same_thread=True this raised
        ProgrammingError and POST /api/abl/people/build returned 500.
        """
        structured.store(_make_entry(content="cross-thread read"))
        with ThreadPoolExecutor(max_workers=1) as pool:
            # .result() re-raises any exception from the worker thread.
            results = pool.submit(structured.query, top_k=5000).result()
        assert len(results) == 1
        assert results[0].content == "cross-thread read"


# --- VectorStore ---


@pytest.mark.chroma
class TestVectorStore:
    def test_store_and_search(self, vector):
        eid = uuid4()
        vector.store(eid, "Python is a programming language")
        results = vector.search("programming", top_k=1)
        assert len(results) == 1
        assert results[0][0] == str(eid)

    def test_search_top_k(self, vector):
        for i in range(5):
            vector.store(uuid4(), f"document about topic {i}")
        results = vector.search("topic", top_k=3)
        assert len(results) == 3

    def test_delete(self, vector):
        eid = uuid4()
        vector.store(eid, "temporary content")
        vector.delete(eid)
        results = vector.search("temporary", top_k=5)
        assert len(results) == 0

    def test_search_empty(self, vector):
        results = vector.search("anything", top_k=5)
        assert len(results) == 0


# --- MemoryStore ---


@pytest.mark.chroma
class TestMemoryStore:
    def test_store_writes_to_both(self, memory_store, structured, vector):
        entry_id = memory_store.store("test fact", "knowledge", tags=["test"])
        # Structured has it
        assert structured.get(entry_id) is not None
        # Vector has it
        results = vector.search("test fact", top_k=1)
        assert len(results) == 1

    def test_query_delegates_to_structured(self, memory_store):
        memory_store.store("the sky is blue", "knowledge")
        memory_store.store("water is wet", "knowledge")
        results = memory_store.query(keyword="sky")
        assert len(results) == 1
        assert results[0].content == "the sky is blue"

    def test_search_delegates_to_vector(self, memory_store):
        memory_store.store("Python is great for data science", "knowledge")
        memory_store.store("cats are cute animals", "knowledge")
        results = memory_store.search("programming languages", top_k=1)
        assert len(results) == 1
        # Semantic search should find Python-related entry
        assert "Python" in results[0].content

    def test_delete_removes_from_both(self, memory_store, structured, vector):
        entry_id = memory_store.store("to be deleted", "knowledge")
        assert memory_store.delete(entry_id) is True
        assert structured.get(entry_id) is None
        results = vector.search("deleted", top_k=5)
        assert len(results) == 0
