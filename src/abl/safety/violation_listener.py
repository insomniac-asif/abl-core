"""v0.14 S5 TY.5 BL-34 — peer-bus listener for ``TOOL_VIOLATION`` envelopes.

Subscribes on ``msg_type == "TOOL_VIOLATION"`` and calls the injected
writer on every matching envelope. Non-violation envelopes never
reach the writer — the bus's own :class:`abl.types.MessageFilter`
pre-filters on ``msg_types``. This is important because the writer
assumes the payload carries :class:`abl.types.ToolViolationPayload`
fields (violation_kind, etc); any slip-through would raise an
``AttributeError``.

Design mirrors :func:`abl.orchestrator.ABLOrchestrator._training_listener`
— subscribe, async iterate, handle ``asyncio.CancelledError`` for
clean shutdown, close the subscription in ``finally``. This file
provides the listener as a standalone class (not an inline method)
so tests don't need a full orchestrator to exercise the pipeline.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable
from typing import Any

from abl.bus.peer_bus import PeerBus
from abl.constants import AgentID
from abl.types import MessageEnvelope, MessageFilter

logger = logging.getLogger(__name__)


class ViolationLogListener:
    """Background subscriber that persists every TOOL_VIOLATION envelope.

    Parameters
    ----------
    bus
        The live :class:`PeerBus` to subscribe against.
    writer
        Sync callable that accepts a :class:`MessageEnvelope`. In
        production, wire :func:`abl.safety.violation_log.make_violation_log_writer`;
        tests append to a list.
    subscriber_id
        The :class:`AgentID` to register under. Defaults to
        ``AgentID.SYSTEM`` so it never collides with the three agents.
    """

    def __init__(
        self,
        bus: PeerBus,
        writer: Callable[[MessageEnvelope], None],
        subscriber_id: AgentID = AgentID.SYSTEM,
    ) -> None:
        self._bus = bus
        self._writer = writer
        self._subscriber_id = subscriber_id
        self._task: asyncio.Task[None] | None = None
        self._sub: Any = None

    def start(self) -> asyncio.Task[None]:
        """Register the subscription synchronously, then drain on a task.

        Subscription registration MUST happen synchronously before any
        :meth:`PeerBus.publish` call, because ``publish`` has no ``await``
        statements — it runs atomically and distributes envelopes to
        whoever is subscribed at the moment of the call. If the
        subscription were deferred into the drain task (which doesn't
        run until the event loop next yields), published envelopes
        would be delivered to an empty subscriber set and lost.

        Calling :meth:`start` while a task is still running is a no-op;
        the existing task is returned.
        """
        if self._task is not None and not self._task.done():
            return self._task
        self._sub = self._bus.subscribe(
            self._subscriber_id,
            filter=MessageFilter(msg_types=frozenset({"TOOL_VIOLATION"})),
        )
        self._task = asyncio.create_task(self._drain())
        return self._task

    async def _drain(self) -> None:
        """Drain the subscription until cancelled."""
        sub = self._sub
        if sub is None:  # pragma: no cover - defensive
            return
        try:
            async for envelope in sub:
                try:
                    self._writer(envelope)
                except Exception:
                    logger.exception(
                        "ViolationLogListener: writer raised on envelope %s",
                        envelope.id,
                    )
        except asyncio.CancelledError:
            pass
        finally:
            sub.close()
            self._sub = None

    async def stop(self) -> None:
        """Cancel the background task and await its completion."""
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None


__all__ = ["ViolationLogListener"]
