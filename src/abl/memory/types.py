"""Memory types — shared across memory package and agents."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from uuid import UUID


@dataclass
class MemoryEntry:
    """A single stored memory.

    AD-304: palace_room / shelf / cross_ref carry Method-of-Loci spatial
    metadata. Legacy records default to "uncategorized" and are
    reclassified during Dream Mode palace walks over time.
    """

    id: UUID
    content: str
    memory_type: str
    tags: list[str] = field(default_factory=list)
    created_at: datetime = field(default_factory=lambda: datetime.now(timezone.utc))
    palace_room: str = "uncategorized"
    shelf: str = ""
    cross_ref: list[str] = field(default_factory=list)
    source: str = ""
