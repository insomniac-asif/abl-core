"""I.5 — CARL Enforcement: runtime checks for previously docs-only invariants.

Converts documentation constraints into executable guards that raise on violation.
Each check corresponds to a CARL domain invariant that was previously only documented.
"""

from __future__ import annotations

from typing import Any, Callable

from pydantic import BaseModel, ConfigDict


class CARLViolation(Exception):
    """Raised when a CARL invariant is violated at runtime."""

    def __init__(self, domain: str, invariant: str, detail: str = "") -> None:
        self.domain = domain
        self.invariant = invariant
        self.detail = detail
        super().__init__(f"CARL [{domain}] {invariant}: {detail}")


class CARLCheck(BaseModel):
    model_config = ConfigDict(frozen=True)
    domain: str
    invariant: str
    passed: bool
    detail: str = ""


class CARLEnforcer:
    """Runtime enforcer for CARL domain invariants.

    Constructor injection:
      _on_violation — callback for violations (logging, alerting)
      _protected_paths — paths that cannot be self-modified
    """

    PROTECTED_PATHS = frozenset({
        "src/abl/safety/",
        "src/abl/consensus/",
        "src/abl/bus/",
    })

    TRIPLET_AGENTS = frozenset({"aurora", "borea", "lis"})

    STORAGE_OWNER = "lis"

    def __init__(
        self,
        _on_violation: Callable[[CARLViolation], None] | None = None,
        _protected_paths: frozenset[str] | None = None,
    ) -> None:
        self._on_violation = _on_violation
        self._protected = _protected_paths or self.PROTECTED_PATHS
        self._checks: list[CARLCheck] = []

    @property
    def checks(self) -> list[CARLCheck]:
        return list(self._checks)

    def check_storage_owner(self, agent_name: str, operation: str) -> CARLCheck:
        """Lis owns all storage — Aurora and Borea never write to disk."""
        passed = agent_name == self.STORAGE_OWNER
        check = CARLCheck(
            domain="storage", invariant="lis_owns_storage",
            passed=passed,
            detail=f"{agent_name} attempted {operation}",
        )
        self._checks.append(check)
        if not passed:
            v = CARLViolation("storage", "lis_owns_storage",
                              f"{agent_name} cannot perform {operation} — only Lis writes to disk")
            if self._on_violation:
                self._on_violation(v)
            raise v
        return check

    def check_protected_path(self, path: str, modifier: str) -> CARLCheck:
        """Protected paths cannot be self-modified."""
        violated = any(path.startswith(p) for p in self._protected)
        check = CARLCheck(
            domain="selfmod", invariant="protected_paths",
            passed=not violated,
            detail=f"{modifier} attempted to modify {path}",
        )
        self._checks.append(check)
        if violated:
            v = CARLViolation("selfmod", "protected_paths",
                              f"{path} is protected — self-modification blocked")
            if self._on_violation:
                self._on_violation(v)
            raise v
        return check

    def check_subagent_consensus(self, agent_name: str) -> CARLCheck:
        """Subagents propose, triplet votes — subagents do NOT participate in consensus."""
        is_triplet = agent_name in self.TRIPLET_AGENTS
        check = CARLCheck(
            domain="consensus", invariant="subagent_no_vote",
            passed=is_triplet,
            detail=f"{agent_name} attempted to vote",
        )
        self._checks.append(check)
        if not is_triplet:
            v = CARLViolation("consensus", "subagent_no_vote",
                              f"{agent_name} is not a triplet member — cannot participate in consensus")
            if self._on_violation:
                self._on_violation(v)
            raise v
        return check

    def check_frozen_model(self, model: Any) -> CARLCheck:
        """All Pydantic config models must use frozen=True."""
        is_frozen = getattr(getattr(model, "model_config", {}), "get", lambda k, d: d)("frozen", False)
        if hasattr(model, "model_config") and isinstance(model.model_config, dict):
            is_frozen = model.model_config.get("frozen", False)
        check = CARLCheck(
            domain="config", invariant="frozen_models",
            passed=is_frozen,
            detail=f"{type(model).__name__} frozen={is_frozen}",
        )
        self._checks.append(check)
        if not is_frozen:
            v = CARLViolation("config", "frozen_models",
                              f"{type(model).__name__} must be frozen")
            if self._on_violation:
                self._on_violation(v)
            raise v
        return check

    def check_import_direction(self, source_module: str, target_module: str) -> CARLCheck:
        """One-directional imports: types <- bus <- agents <- orchestrator."""
        LAYER_ORDER = {"types": 0, "bus": 1, "agents": 2, "orchestrator": 3, "cli": 4}
        src_layer = LAYER_ORDER.get(source_module, -1)
        tgt_layer = LAYER_ORDER.get(target_module, -1)
        if src_layer == -1 or tgt_layer == -1:
            check = CARLCheck(
                domain="imports", invariant="one_directional",
                passed=True, detail=f"Unknown modules — skipped: {source_module} -> {target_module}",
            )
            self._checks.append(check)
            return check

        passed = src_layer > tgt_layer
        check = CARLCheck(
            domain="imports", invariant="one_directional",
            passed=passed,
            detail=f"{source_module}(L{src_layer}) -> {target_module}(L{tgt_layer})",
        )
        self._checks.append(check)
        if not passed:
            v = CARLViolation("imports", "one_directional",
                              f"{source_module} cannot import from {target_module} — wrong direction")
            if self._on_violation:
                self._on_violation(v)
            raise v
        return check

    def check_redteam_kitsune_gate(self, agent_name: str, has_kitsune_gate: bool) -> CARLCheck:
        """ALL Red Team external operations require Kitsune approval."""
        check = CARLCheck(
            domain="redteam", invariant="kitsune_required",
            passed=has_kitsune_gate,
            detail=f"{agent_name} kitsune_gate={has_kitsune_gate}",
        )
        self._checks.append(check)
        if not has_kitsune_gate:
            v = CARLViolation("redteam", "kitsune_required",
                              f"{agent_name} must have Kitsune gate for external operations")
            if self._on_violation:
                self._on_violation(v)
            raise v
        return check

    def summary(self) -> dict[str, Any]:
        """Return summary of all checks run."""
        passed = sum(1 for c in self._checks if c.passed)
        failed = sum(1 for c in self._checks if not c.passed)
        return {
            "total": len(self._checks),
            "passed": passed,
            "failed": failed,
            "domains_checked": list({c.domain for c in self._checks}),
        }
