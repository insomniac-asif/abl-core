"""Import an inherited note archive into canonical Lis memory — low-confidence +
provenance, so ABL gains the operator's history WITHOUT it ever overriding what
he says now (operator authority + retirement still win).

Bulk-inserts directly into the MemoryStore (bypassing the per-write contradiction
check — archival import shouldn't trigger Jordan-style escalations); tags every note
``inherited`` with a low confidence (default 0.3). Project/dev notes are typed
``build_history`` so they don't surface as *personal* fact (the band-aid lesson);
the rest import as ``personal``.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Iterable

logger = logging.getLogger(__name__)

# notes mentioning these are old ABL-project/dev material, not personal facts.
_PROJECT_MARKERS = (
    "v0.", "subagent", "consensus", "peer bus", "pytest", "def ", "import ",
    "```", "orchestrator", "kitsune", "carl", "mirofish", "pegasus", "deepseek",
    "refactor", "endpoint", "schema", "build plan", "commit",
)
# old refusals/hedges from a prior ABL — never worth importing.
_NOISE = (
    "i don't have", "i don't know", "i cannot", "i can't", "no additional",
    "as an ai", "i apologize", "i'm unable",
)


def _looks_project(text: str) -> bool:
    t = text.lower()
    return any(m in t for m in _PROJECT_MARKERS)


def _is_noise(text: str) -> bool:
    t = text.lower()
    return any(p in t for p in _NOISE)


def load_jsonl_notes(path: str | Path) -> list[dict]:
    """Load a JSONL archive (one note object per line; tolerant of junk lines)."""
    p = Path(path)
    if not p.exists():
        return []
    out: list[dict] = []
    for line in p.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
            out.append(obj if isinstance(obj, dict) else {"text": str(obj)})
        except Exception:
            continue
    return out


def import_archive(
    memory_store: Any,
    notes: Iterable[Any],
    *,
    confidence_scorer: Any = None,
    confidence: float = 0.3,
    source: str = "inherited",
    limit: int | None = None,
) -> int:
    """Bulk-import notes into ``memory_store`` at low confidence + provenance.
    Returns the count imported."""
    n = 0
    for note in notes:
        text = (note.get("text") if isinstance(note, dict) else str(note)) or ""
        text = text.strip()
        if len(text) < 20 or _is_noise(text):
            continue
        mtype = "build_history" if _looks_project(text) else "personal"
        origin = note.get("source", source) if isinstance(note, dict) else source
        try:
            mid = memory_store.store(text, mtype, tags=["inherited", f"src:{origin}"])
        except Exception:
            logger.warning("archive import: store failed for a note", exc_info=True)
            continue
        if confidence_scorer is not None:
            try:
                confidence_scorer.propose(str(mid), confidence, "inherited archive (low-trust)")
            except Exception:
                pass
        n += 1
        if limit and n >= limit:
            break
    logger.info("archive import: %d notes imported (confidence=%.2f, source=%s)",
                n, confidence, source)
    return n
