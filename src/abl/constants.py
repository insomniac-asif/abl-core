"""System-wide enums and constants for the ABL triplet agent system."""

from enum import Enum


class AgentID(str, Enum):
    """Identifies every entity that can send messages or take actions."""
    AURORA = "aurora"
    BOREA = "borea"
    LIS = "lis"
    HUMAN = "human"
    SYSTEM = "system"


class ConsensusCategory(str, Enum):
    """Action types requiring 3/3 unanimous vote."""
    SELF_MODIFICATION = "self_modification"
    AGENT_SPAWN = "agent_spawn"
    ARCHITECTURE_CHANGE = "architecture_change"
    EXTERNAL_ACCESS = "external_access"
    PERMISSION_CHANGE = "permission_change"
    TOOL_EXECUTION = "tool_execution"  # v0.14 S1a — Borea toolbelt (AD-298/299)
    CONVERSATION = "conversation"  # fusion: per-turn 3/3 vote on a chat reply (not
    # an external action). Pro-consensus, not a fast-path: it makes ordinary chat
    # go through the same 3/3 gate. NOT in autonomy._ALWAYS_HUMAN and does not set
    # requires_human, so it never auto-escalates — a normal turn is agent-voted.


class PermissionLevel(str, Enum):
    """Permission tiers for tool access, in escalating order."""
    READ_ONLY = "read_only"
    AGENT_SCOPE = "agent_scope"
    CONSENSUS_REQUIRED = "consensus_required"
    HUMAN_REQUIRED = "human_required"


class UserRole(str, Enum):
    """User identity role — determines access scope and permissions."""
    OPERATOR = "operator"      # the operator — full access, tiebreaker authority
    DEVELOPER = "developer"    # Claude Code — read/write code, no consensus override, no personal memory
    GUEST = "guest"            # Future: limited interaction


class LogEventType(str, Enum):
    """Structured log event categories."""
    LLM_CALL = "llm_call"
    TOOL_EXECUTION = "tool_execution"
    CONSENSUS_VOTE = "consensus_vote"
    BUS_MESSAGE = "bus_message"
    SYSTEM_EVENT = "system_event"
    CONFIG_LOADED = "config_loaded"


# --- Scalar Constants ---

SYSTEM_VERSION: str = "0.1.0"
DEFAULT_CONSENSUS_TIMEOUT: int = 60  # seconds
MAX_SPAWNED_AGENTS: int = 3
BUS_DB_FILENAME: str = "bus.sqlite"
MEMORY_DB_FILENAME: str = "memory.sqlite"
LOG_ROTATION_SIZE_MB: int = 100
LOG_ROTATION_KEEP: int = 10

# --- Agent Colors (for console output via Rich) ---

AGENT_COLORS: dict[str, str] = {
    "aurora": "blue",
    "borea": "green",
    "lis": "magenta",
    "system": "white",
    "human": "yellow",
}

# --- Protected Paths (immutable, agents cannot self-modify these) ---

PROTECTED_PATHS: frozenset[str] = frozenset({
    "src/abl/safety/",
    "src/abl/consensus/",
    "src/abl/bus/",
})
