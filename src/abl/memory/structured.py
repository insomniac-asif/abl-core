"""StructuredStore — SQLite-backed storage for memory entries."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from uuid import UUID

from abl.memory.types import MemoryEntry

_PALACE_COLUMNS: tuple[tuple[str, str], ...] = (
    ("palace_room", "TEXT NOT NULL DEFAULT 'uncategorized'"),
    ("shelf", "TEXT NOT NULL DEFAULT ''"),
    ("cross_ref", "TEXT NOT NULL DEFAULT '[]'"),
)


class StructuredStore:
    """SQLite backend for structured memory queries."""

    def __init__(self, db_path: str = ":memory:") -> None:
        # check_same_thread=False: the body (Odysseus) creates this store on the
        # event-loop thread at startup but runs sync work (people build, interest
        # suggestions) via asyncio.to_thread, which lands on a different worker
        # thread each time. CPython's sqlite3 here reports threadsafety == 3
        # (serialized), so sharing one connection across threads is safe — the
        # SQLite library itself serializes access.
        self._conn = sqlite3.connect(db_path, isolation_level=None,
                                     check_same_thread=False)
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.row_factory = sqlite3.Row
        self._create_table()
        self._migrate_palace_columns()

    def _create_table(self) -> None:
        self._conn.execute("""
            CREATE TABLE IF NOT EXISTS memories (
                id TEXT PRIMARY KEY,
                content TEXT NOT NULL,
                memory_type TEXT NOT NULL,
                tags TEXT NOT NULL DEFAULT '[]',
                source TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL,
                palace_room TEXT NOT NULL DEFAULT 'uncategorized',
                shelf TEXT NOT NULL DEFAULT '',
                cross_ref TEXT NOT NULL DEFAULT '[]'
            )
        """)
        self._conn.commit()

    def _migrate_palace_columns(self) -> None:
        """Add palace_* columns to legacy schemas created before AD-304."""
        existing = {
            row["name"]
            for row in self._conn.execute("PRAGMA table_info(memories)").fetchall()
        }
        for column, ddl in _PALACE_COLUMNS:
            if column not in existing:
                self._conn.execute(
                    f"ALTER TABLE memories ADD COLUMN {column} {ddl}"
                )
        self._conn.commit()

    def store(self, entry: MemoryEntry) -> None:
        """Insert a memory entry."""
        self._conn.execute(
            "INSERT INTO memories "
            "(id, content, memory_type, tags, source, created_at, "
            " palace_room, shelf, cross_ref) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                str(entry.id),
                entry.content,
                entry.memory_type,
                json.dumps(entry.tags),
                getattr(entry, "source", ""),
                entry.created_at.isoformat(),
                entry.palace_room,
                entry.shelf,
                json.dumps(entry.cross_ref),
            ),
        )
        self._conn.commit()

    def get(self, entry_id: UUID) -> MemoryEntry | None:
        """Get a single entry by ID."""
        row = self._conn.execute(
            "SELECT * FROM memories WHERE id = ?", (str(entry_id),)
        ).fetchone()
        if row is None:
            return None
        return self._row_to_entry(row)

    def find_by_content(self, content: str) -> UUID | None:
        """Return the id of an existing row with EXACTLY this content, else None.
        Used by the dedup guard so storing identical content twice doesn't create a
        duplicate row + a duplicate vector (the source of the dup-group buildup)."""
        if not content:
            return None
        row = self._conn.execute(
            "SELECT id FROM memories WHERE content = ? LIMIT 1", (content,)
        ).fetchone()
        return UUID(row[0]) if row else None

    def query(
        self,
        keyword: str | None = None,
        memory_type: str | None = None,
        tags: list[str] | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]:
        """Query entries with optional filters."""
        conditions = []
        params: list = []

        if keyword:
            conditions.append("content LIKE ?")
            params.append(f"%{keyword}%")
        if memory_type:
            conditions.append("memory_type = ?")
            params.append(memory_type)
        # Tag filter must be applied IN SQL (before LIMIT), not after — otherwise the
        # LIMIT first grabs the top_k most-recent rows overall and the Python filter
        # only sees those, so a tag whose rows are older than the recency window comes
        # back EMPTY even though matching rows exist (the self-architecture variance
        # regression: arch knowledge sank ~1500 rows deep behind newer memories). Tags
        # are a JSON array string, so OR a LIKE per requested tag (set-intersection
        # semantics); the exact-membership check below still guards substring matches.
        if tags:
            tag_clauses = []
            for t in tags:
                tag_clauses.append("tags LIKE ?")
                params.append(f'%"{t}"%')
            conditions.append("(" + " OR ".join(tag_clauses) + ")")

        where = " AND ".join(conditions) if conditions else "1=1"
        sql = f"SELECT * FROM memories WHERE {where} ORDER BY created_at DESC LIMIT ?"
        params.append(top_k)

        rows = self._conn.execute(sql, params).fetchall()
        results = [self._row_to_entry(row) for row in rows]

        # Exact-tag membership guard: SQL LIKE could loosely match a tag that is a
        # substring of another; keep precise set-intersection semantics here.
        if tags:
            tag_set = set(tags)
            results = [e for e in results if tag_set.intersection(e.tags)]

        return results

    def query_by_room(
        self,
        room: str,
        keyword: str | None = None,
        top_k: int = 10,
    ) -> list[MemoryEntry]:
        """Return memories whose primary room or cross_ref matches `room`."""
        conditions = ["(palace_room = ? OR cross_ref LIKE ?)"]
        params: list = [room, f'%"{room}"%']
        if keyword:
            conditions.append("content LIKE ?")
            params.append(f"%{keyword}%")
        where = " AND ".join(conditions)
        sql = (
            f"SELECT * FROM memories WHERE {where} "
            "ORDER BY created_at DESC LIMIT ?"
        )
        params.append(top_k)
        rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_entry(row) for row in rows]

    def update_palace_room(
        self,
        entry_id: UUID,
        room: str,
        shelf: str = "",
        cross_ref: list[str] | None = None,
    ) -> bool:
        """Reassign spatial metadata for an existing entry (Dream palace walk)."""
        cursor = self._conn.execute(
            "UPDATE memories SET palace_room = ?, shelf = ?, cross_ref = ? "
            "WHERE id = ?",
            (room, shelf, json.dumps(cross_ref or []), str(entry_id)),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def update_content(self, entry_id: UUID, content: str) -> bool:
        """Edit the CONTENT text of an existing entry in place. Preserves id,
        created_at, tags, palace_room, shelf, cross_ref (provenance intact).
        Returns True if the row existed and was updated."""
        cursor = self._conn.execute(
            "UPDATE memories SET content = ? WHERE id = ?",
            (content, str(entry_id)),
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def add_tag(self, entry_id: UUID, tag: str) -> bool:
        """Add a tag to an existing entry. Returns True if found and updated."""
        row = self._conn.execute(
            "SELECT tags FROM memories WHERE id = ?", (str(entry_id),)
        ).fetchone()
        if row is None:
            return False
        tags = json.loads(row["tags"])
        if tag not in tags:
            tags.append(tag)
            self._conn.execute(
                "UPDATE memories SET tags = ? WHERE id = ?",
                (json.dumps(tags), str(entry_id)),
            )
            self._conn.commit()
        return True

    def delete(self, entry_id: UUID) -> bool:
        """Delete an entry. Returns True if found and deleted."""
        cursor = self._conn.execute(
            "DELETE FROM memories WHERE id = ?", (str(entry_id),)
        )
        self._conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()

    @staticmethod
    def _row_to_entry(row: sqlite3.Row) -> MemoryEntry:
        keys = row.keys()
        palace_room = row["palace_room"] if "palace_room" in keys else "uncategorized"
        shelf = row["shelf"] if "shelf" in keys else ""
        raw_cross_ref = row["cross_ref"] if "cross_ref" in keys else "[]"
        try:
            cross_ref = json.loads(raw_cross_ref) if raw_cross_ref else []
        except json.JSONDecodeError:
            cross_ref = []
        source = row["source"] if "source" in keys else ""
        return MemoryEntry(
            id=UUID(row["id"]),
            content=row["content"],
            memory_type=row["memory_type"],
            tags=json.loads(row["tags"]),
            created_at=datetime.fromisoformat(row["created_at"]),
            palace_room=palace_room,
            shelf=shelf,
            cross_ref=cross_ref,
            source=source,
        )
