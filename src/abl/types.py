"""ABL core types — message envelopes, vote records, tool specs, and consensus proposals."""

from __future__ import annotations

import hashlib
import hmac as hmac_mod
from datetime import datetime, timezone
from typing import Annotated, Any, Literal, Union
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from abl.constants import AgentID, ConsensusCategory, PermissionLevel

# --- Type Aliases ---

MsgType = Literal[
    "PROPOSAL", "VOTE", "CHALLENGE", "EXECUTE", "RESULT",
    "TOOL_REQUEST", "TOOL_RESULT",
    "MEMORY_STORE", "MEMORY_QUERY", "MEMORY_RESULT",
    "HEARTBEAT", "KILL", "VETO", "ESCALATION",
    "INFO", "ERROR", "SCREEN_CAPTURED",
    "SUBAGENT_HEARTBEAT", "SUBAGENT_REQUEST",
    "SUBAGENT_RESPONSE", "SUBAGENT_RESOURCE",
    "USER_INPUT",
    "TOOL_VIOLATION",
    "STRESS_LEVEL_CHANGED",
    "HEARTBEAT_STATE_CHANGED",
    "CONVERSATION_REWOUND",
]

ProposalStatus = Literal[
    "pending", "approved", "rejected", "challenged",
    "escalated", "vetoed", "executed",
]

# --- Foundation Types ---


class Action(BaseModel):
    """Describes an action that requires consensus."""

    model_config = ConfigDict(frozen=True)

    actor: AgentID
    action_type: str
    target: str
    parameters: dict[str, Any] = Field(default_factory=dict)
    risk_level: PermissionLevel
    schema_version: int = 1


class VoteRecord(BaseModel):
    """Records a single agent's vote on a proposal."""

    model_config = ConfigDict(frozen=True)

    proposal_id: UUID
    voter: AgentID
    decision: Literal["approve", "reject"]
    reason: str
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    schema_version: int = 1


class ToolSpec(BaseModel):
    """Describes a registered tool's interface."""

    model_config = ConfigDict(frozen=True)

    name: str
    description: str
    category: str
    input_schema: dict[str, Any] = Field(default_factory=dict)
    required_permission: PermissionLevel
    schema_version: int = 1


class MessageFilter(BaseModel):
    """Bus subscription filter. All None = match everything."""

    model_config = ConfigDict(frozen=True)

    sender: AgentID | None = None
    recipient: AgentID | None = None
    msg_types: frozenset[str] | None = None
    since: datetime | None = None
    until: datetime | None = None
    proposal_id: UUID | None = None


# --- Payload Models (discriminated union members) ---


class ProposalPayload(BaseModel):
    """Action proposal submitted for consensus."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["PROPOSAL"] = "PROPOSAL"
    category: ConsensusCategory
    description: str
    action: Action
    expires_at: datetime


class VotePayload(BaseModel):
    """Consensus vote on a proposal."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["VOTE"] = "VOTE"
    proposal_id: UUID
    decision: Literal["approve", "reject"]
    reason: str


class ChallengePayload(BaseModel):
    """Objection to a proposal."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["CHALLENGE"] = "CHALLENGE"
    objection: str
    suggested_revision: str | None = None


class ExecutePayload(BaseModel):
    """Approved action ready for execution."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["EXECUTE"] = "EXECUTE"
    action: Action


class ResultPayload(BaseModel):
    """Result of an executed action."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["RESULT"] = "RESULT"
    success: bool
    output: str
    duration_ms: int


class ToolRequestPayload(BaseModel):
    """Tool execution request."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["TOOL_REQUEST"] = "TOOL_REQUEST"
    tool_name: str
    parameters: dict[str, Any] = Field(default_factory=dict)


class ToolResultPayload(BaseModel):
    """Tool execution result."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["TOOL_RESULT"] = "TOOL_RESULT"
    tool_name: str
    success: bool
    output: str
    duration_ms: int


class MemoryStorePayload(BaseModel):
    """Memory storage request (to Lis)."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["MEMORY_STORE"] = "MEMORY_STORE"
    content: str
    memory_type: str
    tags: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class MemoryQueryPayload(BaseModel):
    """Memory query request (to Lis)."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["MEMORY_QUERY"] = "MEMORY_QUERY"
    query: str
    top_k: int = 5
    filters: dict[str, Any] = Field(default_factory=dict)


class MemoryResultPayload(BaseModel):
    """Memory query result (from Lis)."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["MEMORY_RESULT"] = "MEMORY_RESULT"
    results: list[dict[str, Any]] = Field(default_factory=list)


class HeartbeatPayload(BaseModel):
    """Agent liveness heartbeat."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["HEARTBEAT"] = "HEARTBEAT"
    agent_status: str = "alive"


class KillPayload(BaseModel):
    """System kill switch — immediate halt."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["KILL"] = "KILL"
    reason: str


class VetoPayload(BaseModel):
    """Human veto of a proposal."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["VETO"] = "VETO"
    proposal_id: UUID
    reason: str


class EscalationPayload(BaseModel):
    """Deadlock escalation to human."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["ESCALATION"] = "ESCALATION"
    proposal_id: UUID
    reason: str


class UserInputPayload(BaseModel):
    """User message broadcast to all agents via peer bus."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["USER_INPUT"] = "USER_INPUT"
    text: str
    user_id: str = ""
    user_role: str = "operator"  # UserRole value


class InfoPayload(BaseModel):
    """Informational message."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["INFO"] = "INFO"
    message: str


class ErrorPayload(BaseModel):
    """Error message."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["ERROR"] = "ERROR"
    message: str


class ScreenCapturedPayload(BaseModel):
    """Screen content captured from terminal or screenshot."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["SCREEN_CAPTURED"] = "SCREEN_CAPTURED"
    capture_type: Literal["text", "screenshot"]
    content: str
    source: str = ""


# --- Subagent Payloads (v0.4) ---


class SubagentHeartbeatPayload(BaseModel):
    """Health ping from a subagent to Dragon."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["SUBAGENT_HEARTBEAT"] = "SUBAGENT_HEARTBEAT"
    agent_name: str
    status: str  # SubagentStatus value
    ram_mb: float = 0.0
    bus_msgs_sent: int = 0


class SubagentRequestPayload(BaseModel):
    """Subagent -> triplet proposal or request."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["SUBAGENT_REQUEST"] = "SUBAGENT_REQUEST"
    agent_name: str
    request_type: str  # "scrape", "classify", "experiment", etc.
    description: str = ""
    parameters: dict[str, Any] = Field(default_factory=dict)


class SubagentResponsePayload(BaseModel):
    """Triplet -> subagent directive or result."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["SUBAGENT_RESPONSE"] = "SUBAGENT_RESPONSE"
    target_agent: str  # which subagent this is for
    directive: str  # "hibernate", "resume", "execute", "reject"
    parameters: dict[str, Any] = Field(default_factory=dict)


class SubagentResourcePayload(BaseModel):
    """Resource usage report from a subagent."""

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["SUBAGENT_RESOURCE"] = "SUBAGENT_RESOURCE"
    agent_name: str
    ram_mb: float = 0.0
    cpu_percent: float = 0.0
    bus_msgs_per_min: int = 0
    runtime_s: float = 0.0


class ToolViolationPayload(BaseModel):
    """Tool guard chain rejection — ``PathViolation`` or ``SecurityViolation`` as a bus-wide audit event.

    Published by :func:`abl.tools.violation_bus.make_violation_logger` each
    time ``ToolConsensusGate`` rejects a post-consensus tool request. Lis
    owns the persistence side (per the "Lis owns all storage" rule); the
    orbital HUD can surface rejection rates by counting envelopes of this
    ``msg_type`` without grepping logs.
    """

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["TOOL_VIOLATION"] = "TOOL_VIOLATION"
    violation_kind: Literal["path", "security"]
    violation_type: str = ""
    attempted_action: str = ""
    reason: str = ""


class StressLevelChangedPayload(BaseModel):
    """Operator stress-level transition broadcast (v0.14 S6b BL-41, AD-308).

    Published by Lis whenever :class:`abl.operator.stress_detector.StressDetector`
    reports a level transition on the operator's current message. Aurora and
    Borea subscribe to adjust prompt tone (one suggestion per escalation, no
    nagging). This is **not** a consensus signal — the 3/3 gate is always
    3/3 regardless of stress level. Stress only modulates conversational
    response assembly.
    """

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["STRESS_LEVEL_CHANGED"] = "STRESS_LEVEL_CHANGED"
    previous_level: Literal["normal", "elevated", "high", "critical"]
    current_level: Literal["normal", "elevated", "high", "critical"]
    indicators_triggered: tuple[str, ...] = ()
    suggested_response: str = ""


class HeartbeatStateChangedPayload(BaseModel):
    """Broadcast when Oracle heartbeat state transitions (AD-312/317).

    FailoverController subscribes to trigger remote→local switch.
    """

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["HEARTBEAT_STATE_CHANGED"] = "HEARTBEAT_STATE_CHANGED"
    previous_state: Literal["active", "degraded", "dead"]
    current_state: Literal["active", "degraded", "dead"]
    latency_ms: float = 0.0
    node_name: str = ""


class ConversationRewoundPayload(BaseModel):
    """#59 — a conversation rewind happened; agents drop their own buffer tail.

    Lis broadcasts this after pruning the canonical store (see
    :meth:`abl.agents.lis.LisAgent.rewind_conversation`). Each peer truncates
    the trailing ``dropped_buffer_turns`` entries of its *own*
    ``_conversation_history`` so the rewound turns stop leaking into the next
    prompt. Lis does not reach into peer buffers — the bus does. Like the
    stress broadcast this is a working-context primitive, not a consensus
    signal: the 3/3 gate is unaffected.
    """

    model_config = ConfigDict(frozen=True)

    msg_type: Literal["CONVERSATION_REWOUND"] = "CONVERSATION_REWOUND"
    session_id: UUID
    dropped_buffer_turns: int = 0


# --- Discriminated Union ---

MessagePayload = Annotated[
    Union[
        ProposalPayload, VotePayload, ChallengePayload, ExecutePayload, ResultPayload,
        ToolRequestPayload, ToolResultPayload,
        MemoryStorePayload, MemoryQueryPayload, MemoryResultPayload,
        HeartbeatPayload, KillPayload, VetoPayload, EscalationPayload,
        InfoPayload, ErrorPayload, ScreenCapturedPayload,
        SubagentHeartbeatPayload, SubagentRequestPayload,
        SubagentResponsePayload, SubagentResourcePayload,
        UserInputPayload,
        ToolViolationPayload,
        StressLevelChangedPayload,
        HeartbeatStateChangedPayload,
        ConversationRewoundPayload,
    ],
    Field(discriminator="msg_type"),
]


# --- MessageEnvelope ---


class MessageEnvelope(BaseModel):
    """Wrapper for every message on the peer bus."""

    model_config = ConfigDict(frozen=True)

    id: UUID = Field(default_factory=uuid4)
    sender: AgentID
    recipient: AgentID | Literal["ALL"]
    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    msg_type: MsgType
    priority: int = 0
    proposal_id: UUID | None = None
    trace_id: UUID | None = None
    # #59 — session identity carrier. The peer bus is otherwise
    # session-agnostic; this lets Lis attribute conversational memory to
    # the originating session (so a rewind can prune the *right* turns) and
    # lets tool handlers know which session asked. Optional and defaulted so
    # every existing call site stays valid — no migration.
    session_id: UUID | None = None
    payload: MessagePayload
    signature: str = ""
    schema_version: int = 1

    @model_validator(mode="after")
    def _check_msg_type_consistency(self) -> MessageEnvelope:
        if self.msg_type != self.payload.msg_type:
            raise ValueError(
                f"Envelope msg_type '{self.msg_type}' does not match "
                f"payload msg_type '{self.payload.msg_type}'"
            )
        return self


# --- ConsensusProposal ---


class ConsensusProposal(BaseModel):
    """Full proposal submitted for 3/3 voting."""

    model_config = ConfigDict(frozen=True)

    id: UUID
    category: ConsensusCategory
    proposer: AgentID
    description: str
    action: Action
    created_at: datetime
    expires_at: datetime
    requires_human: bool = False
    votes: dict[str, VoteRecord] = Field(default_factory=dict)
    status: ProposalStatus = "pending"
    trace_id: UUID | None = None
    schema_version: int = 1

    def with_vote(self, vote: VoteRecord) -> ConsensusProposal:
        """Return new proposal with vote added. Raises ValueError on double-voting."""
        voter_key = vote.voter.value
        if voter_key in self.votes:
            raise ValueError(f"Agent {voter_key} has already voted")
        new_votes = {**self.votes, voter_key: vote}
        return self.model_copy(update={"votes": new_votes})


# --- Exports ---

__all__ = [
    "MsgType",
    "ProposalStatus",
    "Action",
    "VoteRecord",
    "ToolSpec",
    "MessageFilter",
    "ProposalPayload",
    "VotePayload",
    "ChallengePayload",
    "ExecutePayload",
    "ResultPayload",
    "ToolRequestPayload",
    "ToolResultPayload",
    "MemoryStorePayload",
    "MemoryQueryPayload",
    "MemoryResultPayload",
    "HeartbeatPayload",
    "KillPayload",
    "VetoPayload",
    "EscalationPayload",
    "InfoPayload",
    "ErrorPayload",
    "ScreenCapturedPayload",
    "SubagentHeartbeatPayload",
    "SubagentRequestPayload",
    "SubagentResponsePayload",
    "SubagentResourcePayload",
    "ToolViolationPayload",
    "StressLevelChangedPayload",
    "HeartbeatStateChangedPayload",
    "ConversationRewoundPayload",
    "MessagePayload",
    "MessageEnvelope",
    "ConsensusProposal",
    "sign_envelope",
    "verify_signature",
    "create_envelope",
]


# --- HMAC Signing ---


def sign_envelope(envelope: MessageEnvelope, secret: str) -> str:
    """Compute HMAC-SHA256 of envelope content, excluding signature and schema_version."""
    canonical = envelope.model_dump_json(exclude={"signature", "schema_version"})
    return hmac_mod.new(
        secret.encode("utf-8"), canonical.encode("utf-8"), hashlib.sha256
    ).hexdigest()


def verify_signature(envelope: MessageEnvelope, secret: str) -> bool:
    """Verify envelope signature using timing-safe comparison."""
    computed = sign_envelope(envelope, secret)
    return hmac_mod.compare_digest(computed, envelope.signature)


def create_envelope(
    sender: AgentID,
    recipient: AgentID | str,
    msg_type: MsgType,
    payload: MessagePayload,
    secret: str,
    priority: int = 0,
    proposal_id: UUID | None = None,
    trace_id: UUID | None = None,
) -> MessageEnvelope:
    """Factory: create a signed MessageEnvelope with auto-generated id and timestamp."""
    if msg_type == "KILL":
        priority = 999
    envelope = MessageEnvelope(
        sender=sender,
        recipient=recipient,
        msg_type=msg_type,
        priority=priority,
        proposal_id=proposal_id,
        trace_id=trace_id,
        payload=payload,
    )
    sig = sign_envelope(envelope, secret)
    return envelope.model_copy(update={"signature": sig})
