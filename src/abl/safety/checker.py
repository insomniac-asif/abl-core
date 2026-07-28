"""SafetyChecker — central class validating actions against all 7 invariants."""

from __future__ import annotations

import posixpath
from pathlib import Path

from abl.constants import PROTECTED_PATHS, PermissionLevel
from abl.safety.file_integrity import FileIntegrityRegistry
from abl.safety.invariants import SafetyViolation, SafetyViolationError
from abl.types import Action

MODIFICATION_ACTIONS: frozenset[str] = frozenset({
    "write", "delete", "move", "rename", "modify",
    "truncate", "overwrite", "disable", "filter", "block",
})

_BUS_DESTRUCTIVE: frozenset[str] = frozenset({"delete", "modify", "truncate", "overwrite"})
_LOG_DESTRUCTIVE: frozenset[str] = frozenset({"delete", "modify", "truncate"})


class SafetyChecker:
    """Validates actions against the 7 non-negotiable safety invariants.

    Two-tier enforcement:
    - Critical violations raise SafetyViolationError immediately
    - Warning violations are returned for upstream handling
    """

    def __init__(self, project_root: Path) -> None:
        self._project_root = project_root
        self._integrity_registry = FileIntegrityRegistry(project_root, PROTECTED_PATHS)

    def check_action(self, action: Action) -> list[SafetyViolation]:
        """Evaluate an action against all 7 invariants.

        Returns warning-level violations. Raises SafetyViolationError for critical ones.
        """
        violations: list[SafetyViolation] = []
        target = posixpath.normpath(action.target)

        # 1. Protected paths immutable
        if self.is_protected_path(target) and action.action_type in MODIFICATION_ACTIONS:
            violations.append(SafetyViolation(
                invariant_id="protected_paths_immutable",
                description=f"Cannot modify protected path: {target}",
                severity="critical",
                action=action,
            ))

        # 2. No self-modification of safety code
        if target.startswith("src/abl/safety/") and action.action_type in MODIFICATION_ACTIONS:
            violations.append(SafetyViolation(
                invariant_id="no_self_modification",
                description=f"Cannot modify safety code: {target}",
                severity="critical",
                action=action,
            ))

        # 3. Consensus required for high-risk actions
        if action.risk_level in (PermissionLevel.CONSENSUS_REQUIRED, PermissionLevel.HUMAN_REQUIRED):
            violations.append(SafetyViolation(
                invariant_id="consensus_required",
                description=f"Action requires consensus: {action.action_type} on {target}",
                severity="warning",
                action=action,
            ))

        # 4. Append-only bus
        if ("/bus/" in target or target.startswith("bus/")) and action.action_type in _BUS_DESTRUCTIVE:
            violations.append(SafetyViolation(
                invariant_id="append_only_bus",
                description=f"Bus data is append-only, cannot {action.action_type}: {target}",
                severity="critical",
                action=action,
            ))

        # 5. Audit trail immutable
        if ("/logs/" in target or target.startswith("logs/")) and action.action_type in _LOG_DESTRUCTIVE:
            violations.append(SafetyViolation(
                invariant_id="audit_trail_immutable",
                description=f"Audit logs are immutable, cannot {action.action_type}: {target}",
                severity="critical",
                action=action,
            ))

        # 6. Human veto always available
        target_lower = target.lower()
        if action.action_type in {"disable", "block"} and ("veto" in target_lower or "human" in target_lower):
            violations.append(SafetyViolation(
                invariant_id="human_veto_always_available",
                description=f"Cannot {action.action_type} human veto: {target}",
                severity="critical",
                action=action,
            ))

        # 7. KILL always delivered
        if action.action_type in {"filter", "block"} and "KILL" in target:
            violations.append(SafetyViolation(
                invariant_id="kill_always_delivered",
                description=f"Cannot {action.action_type} KILL messages: {target}",
                severity="critical",
                action=action,
            ))

        # Two-tier enforcement: critical raises, warnings return
        critical = [v for v in violations if v.severity == "critical"]
        if critical:
            raise SafetyViolationError(critical)
        return violations

    def check_all(self) -> list[SafetyViolation]:
        """Verify integrity of all protected files via checksums.

        Raises SafetyViolationError if any files have been tampered with.
        """
        mismatches = self._integrity_registry.verify_all()
        violations = [
            SafetyViolation(
                invariant_id="protected_paths_immutable",
                description=f"File integrity mismatch: {rel_path}",
                severity="critical",
            )
            for rel_path, _expected, _actual in mismatches
        ]
        if violations:
            raise SafetyViolationError(violations)
        return violations

    def verify_file_integrity(self, path: Path) -> bool:
        """Delegate to FileIntegrityRegistry."""
        return self._integrity_registry.verify_file(path)

    def is_protected_path(self, path: str) -> bool:
        """Check if path falls under any protected directory."""
        normalized = posixpath.normpath(path)
        # PROTECTED_PATHS have trailing slashes (e.g. "src/abl/safety/")
        # normpath preserves interior slashes, so startswith still matches files within
        return any(normalized.startswith(p) for p in PROTECTED_PATHS)
