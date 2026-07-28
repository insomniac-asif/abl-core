"""v0.14 S5 TY.5 BL-34 — append-only JSONL log of tool violations.

Mirrors :mod:`abl.consensus.disagreement_log` structurally. BL-33
wired :func:`abl.tools.violation_bus.make_violation_logger` so every
guard-chain rejection publishes a ``TOOL_VIOLATION`` envelope onto
the peer bus. BL-34 subscribes that channel and persists each
envelope as one JSON line under ``~/.abl/vault/violations.jsonl``
(or ``$ABL_VAULT_DIR/violations.jsonl`` if the env override is set).

Design notes:

- **Consume-only.** This module never imports
  ``BoreaToolbelt``, ``ToolConsensusGate``, or ``ConsensusManager``.
  It reads envelopes from the bus and writes JSONL to disk — nothing
  more. The writer is intentionally decoupled from the gate so guard
  refactors don't touch the log path.
- **Append-only.** Opened in ``"a"`` mode on every write. The file is
  never read back in the hot path; it's a pure audit sink for
  offline analysis and the ``abl violations`` reader (future BL item).
- **Cheap.** Each write is one ``open`` + ``write`` + close. A single
  broken envelope logs an exception and is dropped; the listener
  loop is never interrupted.

File layout: one JSON object per line with keys ``timestamp``,
``trace_id``, ``sender``, ``violation_kind``, ``violation_type``,
``attempted_action``, ``reason``.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from abl.types import MessageEnvelope

logger = logging.getLogger(__name__)


def _default_log_path() -> Path:
    """Return the default violation log path, honoring ``ABL_VAULT_DIR``.

    Resolved at import time so existing consumers see a stable
    ``DEFAULT_VIOLATION_LOG_PATH`` symbol. Tests override via
    monkeypatch + importlib reload, or pass an explicit path to the
    writer factory.
    """
    vault = os.environ.get("ABL_VAULT_DIR")
    base = Path(vault) if vault else Path.home() / ".abl" / "vault"
    return base / "violations.jsonl"


DEFAULT_VIOLATION_LOG_PATH: Path = _default_log_path()
_MAX_TEXT_CHARS: int = 500


def serialize_violation(envelope: MessageEnvelope) -> dict[str, Any]:
    """Flatten a ``TOOL_VIOLATION`` envelope into the JSONL record shape.

    Caller is responsible for ensuring *envelope* actually carries a
    :class:`abl.types.ToolViolationPayload`; non-violation envelopes
    raise ``AttributeError`` on the missing payload fields — the
    listener's pre-filter guarantees this never happens in practice.
    """
    payload = envelope.payload
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "trace_id": str(envelope.trace_id) if envelope.trace_id else None,
        "sender": envelope.sender.value if hasattr(envelope.sender, "value") else str(envelope.sender),
        "violation_kind": getattr(payload, "violation_kind", ""),
        "violation_type": getattr(payload, "violation_type", "")[:_MAX_TEXT_CHARS],
        "attempted_action": getattr(payload, "attempted_action", "")[:_MAX_TEXT_CHARS],
        "reason": getattr(payload, "reason", "")[:_MAX_TEXT_CHARS],
    }


def make_violation_log_writer(
    path: Path | None = None,
) -> Callable[[MessageEnvelope], None]:
    """Return a sync writer that appends ``TOOL_VIOLATION`` envelopes to JSONL.

    The returned callable is synchronous because the underlying write
    is a single open+append (<1 ms). Any I/O exception is logged and
    swallowed so a disk-full condition never propagates into the
    listener task's event loop.
    """
    target: Path = path if path is not None else DEFAULT_VIOLATION_LOG_PATH

    def _write(envelope: MessageEnvelope) -> None:
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            record = serialize_violation(envelope)
            with target.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(record) + "\n")
        except Exception:
            logger.exception(
                "Failed to write violation record for envelope %s", envelope.id
            )

    return _write


__all__ = [
    "DEFAULT_VIOLATION_LOG_PATH",
    "serialize_violation",
    "make_violation_log_writer",
]
