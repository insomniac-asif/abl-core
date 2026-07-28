"""ABL safety subsystem — invariant types, file integrity, checker, and definitions."""

from abl.safety.checker import SafetyChecker
from abl.safety.file_integrity import FileIntegrityRegistry
from abl.safety.order_gate import (
    GateDecision,
    LIVE_TRADE_CATEGORY,
    MONEY_CATEGORIES,
    OrderCaps,
    OrderGateVerdict,
    PAPER_TRADE_CATEGORY,
    ResolvedOrder,
    gate_order,
    order_gate_pre_hook,
)
from abl.safety.invariants import (
    ALL_INVARIANTS,
    APPEND_ONLY_BUS,
    AUDIT_TRAIL_IMMUTABLE,
    CONSENSUS_REQUIRED,
    HUMAN_VETO_ALWAYS_AVAILABLE,
    KILL_ALWAYS_DELIVERED,
    NO_SELF_MODIFICATION,
    PROTECTED_PATHS_IMMUTABLE,
    SafetyInvariant,
    SafetyViolation,
    SafetyViolationError,
)

__all__ = [
    "SafetyInvariant",
    "SafetyViolation",
    "SafetyViolationError",
    "ALL_INVARIANTS",
    "CONSENSUS_REQUIRED",
    "HUMAN_VETO_ALWAYS_AVAILABLE",
    "PROTECTED_PATHS_IMMUTABLE",
    "APPEND_ONLY_BUS",
    "NO_SELF_MODIFICATION",
    "KILL_ALWAYS_DELIVERED",
    "AUDIT_TRAIL_IMMUTABLE",
    "SafetyChecker",
    "FileIntegrityRegistry",
    "GateDecision",
    "OrderCaps",
    "ResolvedOrder",
    "OrderGateVerdict",
    "gate_order",
    "order_gate_pre_hook",
    "MONEY_CATEGORIES",
    "PAPER_TRADE_CATEGORY",
    "LIVE_TRADE_CATEGORY",
]
