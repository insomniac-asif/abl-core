"""Recall walls — the ONE definition of "may this memory ground an answer?".

C3e (trust backlog, 2026-07-18).

WHY THIS MODULE EXISTS
----------------------
The walls that keep bad memories out of LLM grounding were re-implemented three
separate times, because each new retrieval path was written in a tree that could
not import the previous one:

  * ``abl_bridge.is_recallable``            (C2) — operator chat lanes, odysseus tree
  * ``lis._context_recallable``             (C3) — sisters' build_memory_context, abl tree
  * ``sisters_council._c3a_recallable``     (C3a) — council raw-SQL grounding, odysseus tree

Three copies means three chances to drift, and a fourth path written tomorrow gets
none of them. This module is the single definition all of them can converge on.

WHY NOT ENFORCE IN ``MemoryStore`` ITSELF
-----------------------------------------
That was the original C3e proposal, and it is WRONG — verified against the live
callers (74 call sites, 25 files). These need the walled rows BY DESIGN:

  * ``memory/reembed.py:49``      ``query(top_k=100_000)`` — must re-embed every row,
                                  or walled rows silently lose their vectors (C5)
  * ``vault/exporter.py:169``     ``query(top_k=100_000)`` — an export that omits rows
                                  is data loss
  * ``memory/contradiction.py:91`` — must see conflicting rows to detect a conflict
  * ``memory/forgetting.py``, ``vault/integrity.py`` — management passes over everything
  * ``routes/abl_calibrate_routes.py`` — must LIST poison/self-musing rows so the
                                  operator can manage them (filtering them would hide
                                  the very rows the UI exists to curate)
  * ``abl_bridge._friend_recent`` — REQUIRES ``friend:<owner>`` rows (a friend's own
                                  history); ``friend_memory_items`` likewise
  * ``abl_bridge`` transcript block — deliberately INCLUDES ``abl_answer``: ABL's own
                                  turns ARE the conversation transcript

So the store stays neutral and this is an OPT-IN accessor: the documented path for
anything that builds LLM grounding, while raw primitives remain for management,
export, re-embedding and curation. The walls belong to the *grounding* question,
not to the *storage* layer.

USAGE
-----
    from abl.memory.recall_walls import is_recallable, filter_recallable

    entries = filter_recallable(store.query(keyword=term, top_k=60),
                                is_retired=lis.is_retired)[:k]

Raw DB rows work too (``tags`` as a JSON string), which is what a direct-sqlite
caller like the council has::

    if not is_recallable(row, tags_raw=row["tags"]):
        continue
"""

from __future__ import annotations

import json
import re
from typing import Any, Callable, Iterable, Optional

__all__ = [
    "WALL_TAGS", "SELF_MARKER_RE",
    "is_recallable", "filter_recallable", "apply_walls", "explain",
]

#: Tags that disqualify a memory from grounding an answer.
#:   abl_answer  — ABL's own stored answers are not fact (anti-confab cache)
#:   self-musing — ABL's own speculation is not fact
#:   poison      — operator-quarantined via POST /api/abl/calibrate/action, whose
#:                 documented contract is "wrong / quarantined -> kept but never
#:                 retrieved". Honoured here so that contract is finally real.
WALL_TAGS = frozenset({"abl_answer", "self-musing", "poison"})

#: ABL's own speech, by content shape — defense-in-depth for UNTAGGED copies.
#: Measured 2026-07-18: 356 rows carry this prefix but only 107 carry the tag.
SELF_MARKER_RE = re.compile(r"^\s*#?\s*\[(borea|aurora|lis|abl)\]", re.I)

#: Tenant namespace. A ``friend:<owner>`` row is another person's turn and is never
#: the operator's ground truth.
_FRIEND_PREFIX = "friend:"


def _coerce_tags(entry: Any, tags_raw: Any = _FRIEND_PREFIX) -> Optional[set]:
    """Return the tag set, or None if tags were present but UNREADABLE.

    None is the fail-closed signal. Note the deliberate asymmetry:
      * tags ABSENT/empty  -> ``set()``  (a row with no tags carries no wall tag)
      * tags UNPARSEABLE   -> ``None``   (we cannot prove it is safe, so drop it)
    Conflating those would either over-block every untagged row or let a corrupt
    tag list through, and only one of those two is a safety failure.
    """
    raw = getattr(entry, "tags", None) if tags_raw is _FRIEND_PREFIX else tags_raw
    if raw is None or raw == "" or raw == []:
        return set()
    if isinstance(raw, (list, tuple, set, frozenset)):
        return {str(t) for t in raw}
    if isinstance(raw, str):
        try:
            parsed = json.loads(raw)
        except Exception:
            return None
        if isinstance(parsed, list):
            return {str(t) for t in parsed}
        return {str(parsed)}
    return None


def is_recallable(
    entry: Any,
    *,
    tags_raw: Any = _FRIEND_PREFIX,
    is_retired: Optional[Callable[[Any], bool]] = None,
    seen_ids: Optional[set] = None,
    exclude_abl_answer: bool = True,
    exclude_self_musing: bool = True,
    exclude_poison: bool = True,
    exclude_friend: bool = True,
    exclude_retired: bool = True,
) -> bool:
    """True if `entry` may be surfaced as factual grounding.

    Every wall is opt-OUT, so a new call site is safe by DEFAULT — the property the
    three hand-rolled copies did not have. Flags exist to reproduce a specific
    site's historical semantics, not to be turned off casually:

      * ``exclude_abl_answer=False`` — the conversation-transcript block, where
        ABL's own turns legitimately ARE the transcript.
      * ``exclude_friend=False`` — the friend-facing lanes, which must see that
        friend's own rows.

    ``entry`` may be a MemoryEntry-like object (``.tags``/``.content``/``.id``) or a
    raw DB row, in which case pass ``tags_raw=row["tags"]``.
    """
    tags = _coerce_tags(entry, tags_raw)
    if tags is None:            # unreadable tags -> fail CLOSED
        return False

    if exclude_retired and is_retired is not None:
        try:
            if is_retired(_get(entry, "id")):
                return False
        except Exception:
            pass                # a broken retirement oracle must not block recall

    if seen_ids is not None and _get(entry, "id") in seen_ids:
        return False

    walls = set()
    if exclude_abl_answer:
        walls.add("abl_answer")
    if exclude_self_musing:
        walls.add("self-musing")
    if exclude_poison:
        walls.add("poison")
    if tags & walls:
        return False

    if exclude_friend and any(t.startswith(_FRIEND_PREFIX) for t in tags):
        return False

    if exclude_self_musing:
        try:
            if SELF_MARKER_RE.match(_get(entry, "content") or ""):
                return False
        except Exception:
            pass
    return True


def _get(entry: Any, attr: str) -> Any:
    """Attribute or mapping-key access — raw sqlite3.Row supports the latter."""
    v = getattr(entry, attr, None)
    if v is None:
        try:
            v = entry[attr]
        except Exception:
            v = None
    return v


def filter_recallable(entries: Iterable[Any], **kw) -> list:
    """Filter an iterable through :func:`is_recallable`, preserving order.

    Over-fetch before calling this and slice AFTER — filtering a page of exactly k
    rows silently returns fewer than k, which reads as "no memory matched" rather
    than "your grounding was walled". (That bug is why the council over-fetches.)
    """
    seen = kw.get("seen_ids")
    out = []
    for e in entries or []:
        if is_recallable(e, **kw):
            out.append(e)
            if seen is not None:
                eid = _get(e, "id")
                if eid is not None:
                    seen.add(eid)
    return out


def apply_walls(entries: Iterable[Any], *, env_var: str = "ABL_RECALL_WALLS",
                is_retired: Optional[Callable[[Any], bool]] = None,
                logger: Any = None, label: str = "", **kw) -> list:
    """Env-gated, FAIL-OPEN filter for call sites (C3d).

    The wall semantics live in :func:`is_recallable`; this adds only the *rollout*
    policy every caller was otherwise re-implementing:

      * ``<env_var>=off`` restores pre-wall behavior with no code change,
      * an import/predicate failure passes the entries through UNFILTERED and says
        so loudly — a grounding path that silently stopped walling would be worse
        than one that is noisy about it,
      * the drop count is logged, so shadow data exists before anyone trusts it.

    Callers should OVER-FETCH and slice after: filtering a page of exactly k rows
    returns fewer than k, which reads as "no memory matched" rather than "your
    grounding was walled".
    """
    items = list(entries or [])
    try:
        import os as _os
        if _os.environ.get(env_var, "on").strip().lower() == "off":
            return items
        kept = filter_recallable(items, is_retired=is_retired, **kw)
        if logger is not None and len(kept) != len(items):
            try:
                logger.info("recall walls%s: dropped %d/%d",
                            (" [" + label + "]") if label else "",
                            len(items) - len(kept), len(items))
            except Exception:
                pass
        return kept
    except Exception:
        if logger is not None:
            try:
                logger.warning("recall walls%s UNAVAILABLE — entries NOT filtered",
                               (" [" + label + "]") if label else "", exc_info=True)
            except Exception:
                pass
        return items


def explain(entry: Any, tags_raw: Any = _FRIEND_PREFIX, **kw) -> str:
    """Why a row was walled — for audit lines and debugging, never for control flow."""
    tags = _coerce_tags(entry, tags_raw)
    if tags is None:
        return "unreadable-tags"
    for t in sorted(tags & WALL_TAGS):
        return f"tag:{t}"
    if any(t.startswith(_FRIEND_PREFIX) for t in tags):
        return "tenant:friend"
    try:
        if SELF_MARKER_RE.match(_get(entry, "content") or ""):
            return "self-marker-prefix"
    except Exception:
        pass
    return "recallable"
