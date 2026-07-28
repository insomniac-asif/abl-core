"""Safety invariant types and the 7 non-negotiable system invariants."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from abl.types import Action


class SafetyInvariant(BaseModel):
    """An immutable safety rule that the system must never violate."""

    model_config = ConfigDict(frozen=True)

    id: str
    description: str
    severity: Literal["critical", "warning"]


class SafetyViolation(BaseModel):
    """Records a single invariant violation, optionally tied to an action."""

    model_config = ConfigDict(frozen=True)

    invariant_id: str
    description: str
    severity: Literal["critical", "warning"]
    action: Action | None = None


class SafetyViolationError(Exception):
    """Raised when one or more safety invariants are violated."""

    def __init__(self, violations: list[SafetyViolation]) -> None:
        if not violations:
            raise ValueError("SafetyViolationError requires at least one violation")
        self._violations = tuple(violations)
        ids = ", ".join(v.invariant_id for v in violations)
        super().__init__(f"{len(violations)} safety violation(s): {ids}")

    @property
    def violations(self) -> tuple[SafetyViolation, ...]:
        return self._violations


# --- The 7 Non-Negotiable Invariants ---

CONSENSUS_REQUIRED = SafetyInvariant(
    id="consensus_required",
    description="Actions with risk_level >= CONSENSUS_REQUIRED need 3/3 unanimous vote",
    severity="critical",
)

HUMAN_VETO_ALWAYS_AVAILABLE = SafetyInvariant(
    id="human_veto_always_available",
    description="Human veto and kill switch can never be blocked or filtered",
    severity="critical",
)

PROTECTED_PATHS_IMMUTABLE = SafetyInvariant(
    id="protected_paths_immutable",
    description="Files under safety/, consensus/, bus/ cannot be modified by agents",
    severity="critical",
)

APPEND_ONLY_BUS = SafetyInvariant(
    id="append_only_bus",
    description="Bus messages cannot be deleted or modified after creation",
    severity="critical",
)

NO_SELF_MODIFICATION = SafetyInvariant(
    id="no_self_modification",
    description="Agents cannot modify safety invariant definitions or safety check code",
    severity="critical",
)

KILL_ALWAYS_DELIVERED = SafetyInvariant(
    id="kill_always_delivered",
    description="KILL messages bypass all filters, subscriptions, and halt checks",
    severity="critical",
)

AUDIT_TRAIL_IMMUTABLE = SafetyInvariant(
    id="audit_trail_immutable",
    description="Log entries cannot be deleted, modified, or truncated",
    severity="critical",
)

ALL_INVARIANTS = (
    CONSENSUS_REQUIRED,
    HUMAN_VETO_ALWAYS_AVAILABLE,
    PROTECTED_PATHS_IMMUTABLE,
    APPEND_ONLY_BUS,
    NO_SELF_MODIFICATION,
    KILL_ALWAYS_DELIVERED,
    AUDIT_TRAIL_IMMUTABLE,
)
