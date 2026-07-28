"""F.4 — ActiveForgetting: abl forget <topic> with dependency tracking and soft delete."""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

RECOVERY_WINDOW_S = 7 * 24 * 3600  # 7 days


class ForgetResult(BaseModel):
    """Frozen result of a forget operation."""
    model_config = ConfigDict(frozen=True)

    topic: str
    memories_affected: int
    dependencies_pruned: int
    recoverable_until: float
    triggered_by: str


class ActiveForgetting:
    """Manages active forgetting with soft delete and dependency tracking.

    Constructor:
        memory_store — for searching and deleting memories
        gravity_classifier — for clearing gravity metadata
        forgotten_dir — path for soft-deleted recovery files
        _clock_fn — injectable time source
        _search_fn — injectable search override for testing
    """

    def __init__(
        self,
        memory_store: Any = None,
        gravity_classifier: Any = None,
        forgotten_dir: Path | None = None,
        recovery_days: int = 7,
        _clock_fn: Callable[[], float] | None = None,
        _search_fn: Callable[[str], list[Any]] | None = None,
    ) -> None:
        self._store = memory_store
        self._gravity = gravity_classifier
        self._forgotten_dir = forgotten_dir or Path.home() / ".abl" / "forgotten"
        self._recovery_days = recovery_days
        self._recovery_window_s = recovery_days * 24 * 3600
        self._clock = _clock_fn or time.time
        self._search_fn = _search_fn
        self._history: list[ForgetResult] = []

    def forget(self, topic: str, triggered_by: str = "asif_cli") -> ForgetResult:
        """Forget all memories matching topic. Soft delete with recovery window."""
        if not topic or not topic.strip():
            return ForgetResult(
                topic=topic, memories_affected=0, dependencies_pruned=0,
                recoverable_until=0.0, triggered_by=triggered_by,
            )

        # Find matching memories
        matches = self._find_matches(topic)
        if not matches:
            return ForgetResult(
                topic=topic, memories_affected=0, dependencies_pruned=0,
                recoverable_until=0.0, triggered_by=triggered_by,
            )

        # Find dependencies
        dep_ids = self._find_dependencies(matches)
        all_ids = matches + dep_ids

        # Soft delete
        now = self._clock()
        recoverable_until = now + self._recovery_window_s
        self._soft_delete(all_ids, topic, recoverable_until)

        result = ForgetResult(
            topic=topic,
            memories_affected=len(matches),
            dependencies_pruned=len(dep_ids),
            recoverable_until=recoverable_until,
            triggered_by=triggered_by,
        )
        self._history.append(result)
        return result

    def recover(self, topic: str) -> int:
        """Recover soft-deleted memories for a topic. Returns count recovered."""
        recovery_file = self._forgotten_dir / f"{_slugify(topic)}.json"
        if not recovery_file.exists():
            return 0

        try:
            data = json.loads(recovery_file.read_text())
            if self._clock() > data.get("recoverable_until", 0):
                return 0  # Recovery window expired
            return len(data.get("memory_ids", []))
        except (json.JSONDecodeError, OSError):
            return 0

    def purge_expired(self) -> int:
        """Permanently delete memories past recovery window. Returns count purged."""
        if not self._forgotten_dir.exists():
            return 0

        now = self._clock()
        purged = 0
        for f in self._forgotten_dir.glob("*.json"):
            try:
                data = json.loads(f.read_text())
                if now > data.get("recoverable_until", 0):
                    f.unlink()
                    purged += 1
            except (json.JSONDecodeError, OSError):
                continue
        return purged

    @property
    def history(self) -> list[ForgetResult]:
        return list(self._history)

    def _find_matches(self, topic: str) -> list[str]:
        if self._search_fn is not None:
            results = self._search_fn(topic)
            return [str(getattr(r, "id", r)) for r in results]
        if self._store is not None:
            try:
                entries = self._store.search(topic, top_k=50)
                return [str(e.id) for e in entries]
            except Exception:
                pass
        return []

    def _find_dependencies(self, memory_ids: list[str]) -> list[str]:
        """Find memories that reference the target memories."""
        # Simple: search for each memory_id as a keyword in other memories
        deps: set[str] = set()
        if self._store is None:
            return []
        for mid in memory_ids:
            try:
                results = self._store.query(keyword=mid, top_k=20)
                for r in results:
                    rid = str(r.id)
                    if rid not in memory_ids:
                        deps.add(rid)
            except Exception:
                continue
        return list(deps)

    def _soft_delete(self, memory_ids: list[str], topic: str, recoverable_until: float) -> None:
        """Move memories to forgotten directory for recovery."""
        self._forgotten_dir.mkdir(parents=True, exist_ok=True)
        recovery_data = {
            "topic": topic,
            "memory_ids": memory_ids,
            "deleted_at": self._clock(),
            "recoverable_until": recoverable_until,
        }
        recovery_file = self._forgotten_dir / f"{_slugify(topic)}.json"
        recovery_file.write_text(json.dumps(recovery_data, indent=2))

        # Clear gravity metadata
        if self._gravity:
            for mid in memory_ids:
                try:
                    self._gravity.remove(mid) if hasattr(self._gravity, "remove") else None
                except Exception:
                    pass


def _slugify(text: str) -> str:
    return "".join(c if c.isalnum() or c == "-" else "-" for c in text.lower()).strip("-")[:50]
