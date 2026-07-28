"""Tests for abl.safety module."""

import pytest

from abl.constants import AgentID, PermissionLevel
from abl.types import Action
from abl.safety.checker import SafetyChecker
from abl.safety.invariants import (
    SafetyInvariant,
    SafetyViolation,
    SafetyViolationError,
    ALL_INVARIANTS,
    CONSENSUS_REQUIRED,
    HUMAN_VETO_ALWAYS_AVAILABLE,
    PROTECTED_PATHS_IMMUTABLE,
    APPEND_ONLY_BUS,
    NO_SELF_MODIFICATION,
    KILL_ALWAYS_DELIVERED,
    AUDIT_TRAIL_IMMUTABLE,
)


class TestSafetyInvariant:
    def test_all_seven_invariants_exist(self):
        """All 7 invariants exist as module-level constants."""
        constants = [
            CONSENSUS_REQUIRED,
            HUMAN_VETO_ALWAYS_AVAILABLE,
            PROTECTED_PATHS_IMMUTABLE,
            APPEND_ONLY_BUS,
            NO_SELF_MODIFICATION,
            KILL_ALWAYS_DELIVERED,
            AUDIT_TRAIL_IMMUTABLE,
        ]
        assert len(constants) == 7
        for c in constants:
            assert isinstance(c, SafetyInvariant)

    def test_invariant_has_required_fields(self):
        """Each invariant has id, description, severity fields."""
        for inv in ALL_INVARIANTS:
            assert isinstance(inv.id, str)
            assert isinstance(inv.description, str)
            assert inv.severity in ("critical", "warning")

    def test_invariants_are_frozen(self):
        """All invariants are frozen (immutable)."""
        with pytest.raises(Exception):
            CONSENSUS_REQUIRED.id = "modified"

    def test_all_invariants_tuple_has_seven_entries(self):
        """ALL_INVARIANTS tuple contains exactly 7 entries."""
        assert isinstance(ALL_INVARIANTS, tuple)
        assert len(ALL_INVARIANTS) == 7

    def test_all_invariants_are_critical(self):
        """All 7 invariants have severity 'critical'."""
        for inv in ALL_INVARIANTS:
            assert inv.severity == "critical"

    def test_each_invariant_has_unique_id(self):
        """Each invariant has a unique id."""
        ids = [inv.id for inv in ALL_INVARIANTS]
        assert len(ids) == len(set(ids))


class TestSafetyViolation:
    def test_construction_basic(self):
        """Construction with invariant_id, description, severity."""
        v = SafetyViolation(
            invariant_id="consensus_required",
            description="Consensus vote missing",
            severity="critical",
        )
        assert v.invariant_id == "consensus_required"
        assert v.description == "Consensus vote missing"
        assert v.severity == "critical"

    def test_construction_with_action(self):
        """Construction with optional action field."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="file_write",
            target="src/abl/safety/invariants.py",
            risk_level=PermissionLevel.CONSENSUS_REQUIRED,
        )
        v = SafetyViolation(
            invariant_id="no_self_modification",
            description="Agent tried to modify safety code",
            severity="critical",
            action=action,
        )
        assert v.action is not None
        assert v.action.actor == AgentID.AURORA

    def test_frozen(self):
        """Frozen (immutable)."""
        v = SafetyViolation(
            invariant_id="test",
            description="test",
            severity="critical",
        )
        with pytest.raises(Exception):
            v.invariant_id = "modified"

    def test_action_defaults_to_none(self):
        """action defaults to None."""
        v = SafetyViolation(
            invariant_id="test",
            description="test",
            severity="critical",
        )
        assert v.action is None


class TestSafetyViolationError:
    def test_stores_violations(self):
        """Stores violations list."""
        v1 = SafetyViolation(
            invariant_id="a", description="a", severity="critical"
        )
        v2 = SafetyViolation(
            invariant_id="b", description="b", severity="warning"
        )
        err = SafetyViolationError([v1, v2])
        assert len(err.violations) == 2

    def test_is_exception_subclass(self):
        """Is an Exception subclass."""
        v = SafetyViolation(
            invariant_id="test", description="test", severity="critical"
        )
        err = SafetyViolationError([v])
        assert isinstance(err, Exception)

    def test_violations_property_returns_tuple(self):
        """violations property returns an immutable tuple."""
        v = SafetyViolation(
            invariant_id="test", description="test", severity="critical"
        )
        err = SafetyViolationError([v])
        assert err.violations == (v,)
        assert isinstance(err.violations, tuple)

    def test_rejects_empty_violations(self):
        """Raises ValueError when constructed with empty list."""
        with pytest.raises(ValueError, match="at least one"):
            SafetyViolationError([])

    def test_str_includes_invariant_ids(self):
        """Error message includes violated invariant ids."""
        v = SafetyViolation(
            invariant_id="consensus_required",
            description="missing vote",
            severity="critical",
        )
        err = SafetyViolationError([v])
        assert "consensus_required" in str(err)


class TestSafetyPackageExports:
    def test_init_reexports_all_types(self):
        """__init__.py re-exports all public names."""
        from abl.safety import (
            SafetyInvariant,
            SafetyViolation,
            SafetyViolationError,
            ALL_INVARIANTS,
            CONSENSUS_REQUIRED,
        )
        assert len(ALL_INVARIANTS) == 7


class TestFileIntegrityRegistry:
    """Tests for FileIntegrityRegistry using tmp_path fixtures."""

    @pytest.fixture()
    def protected_tree(self, tmp_path):
        """Create a tmp_path with protected-like directory structure."""
        safety_dir = tmp_path / "src" / "abl" / "safety"
        safety_dir.mkdir(parents=True)
        (safety_dir / "__init__.py").write_text("# safety init")
        (safety_dir / "invariants.py").write_text("# invariants code")

        bus_dir = tmp_path / "src" / "abl" / "bus"
        bus_dir.mkdir(parents=True)
        (bus_dir / "__init__.py").write_text("# bus init")

        return tmp_path

    @pytest.fixture()
    def registry(self, protected_tree):
        from abl.safety.file_integrity import FileIntegrityRegistry

        protected_paths = frozenset({"src/abl/safety/", "src/abl/bus/"})
        return FileIntegrityRegistry(protected_tree, protected_paths)

    def test_computes_checksums_for_protected_files(self, registry):
        """Checksums dict is non-empty and contains known files."""
        assert len(registry.checksums) == 3
        assert "src/abl/safety/__init__.py" in registry.checksums
        assert "src/abl/safety/invariants.py" in registry.checksums
        assert "src/abl/bus/__init__.py" in registry.checksums

    def test_compute_checksum_is_consistent(self, registry, protected_tree):
        """Compute twice for same file — assert equal and 64 hex chars."""
        path = protected_tree / "src" / "abl" / "safety" / "__init__.py"
        h1 = registry.compute_checksum(path)
        h2 = registry.compute_checksum(path)
        assert h1 == h2
        assert len(h1) == 64

    def test_verify_file_unchanged(self, registry, protected_tree):
        """verify_file returns True for unchanged file."""
        path = protected_tree / "src" / "abl" / "safety" / "__init__.py"
        assert registry.verify_file(path) is True

    def test_verify_file_modified(self, registry, protected_tree):
        """verify_file returns False for modified file."""
        path = protected_tree / "src" / "abl" / "safety" / "__init__.py"
        path.write_text("# TAMPERED")
        assert registry.verify_file(path) is False

    def test_verify_all_clean(self, registry):
        """verify_all returns empty list for clean state."""
        assert registry.verify_all() == []

    def test_verify_all_tampered(self, registry, protected_tree):
        """verify_all returns mismatch tuple for tampered file."""
        path = protected_tree / "src" / "abl" / "safety" / "invariants.py"
        path.write_text("# TAMPERED")
        mismatches = registry.verify_all()
        assert len(mismatches) == 1
        rel_path, expected, actual = mismatches[0]
        assert rel_path == "src/abl/safety/invariants.py"
        assert expected != actual
        assert len(expected) == 64
        assert len(actual) == 64

    def test_verify_file_deleted(self, registry, protected_tree):
        """verify_file returns False when file has been deleted."""
        path = protected_tree / "src" / "abl" / "safety" / "__init__.py"
        path.unlink()
        assert registry.verify_file(path) is False

    def test_checksums_property_returns_dict(self, registry):
        """checksums property returns a dict."""
        assert isinstance(registry.checksums, dict)

    def test_verify_all_deleted_file(self, registry, protected_tree):
        """verify_all reports MISSING for deleted files."""
        path = protected_tree / "src" / "abl" / "bus" / "__init__.py"
        path.unlink()
        mismatches = registry.verify_all()
        assert len(mismatches) == 1
        rel_path, expected, actual = mismatches[0]
        assert rel_path == "src/abl/bus/__init__.py"
        assert len(expected) == 64
        assert actual == "MISSING"


class TestSafetyCheckerAction:
    """Tests for SafetyChecker.check_action two-tier enforcement."""

    @pytest.fixture()
    def checker(self, tmp_path):
        """Checker with tmp_path containing protected dirs with files."""
        for subdir in ["src/abl/safety", "src/abl/consensus", "src/abl/bus"]:
            d = tmp_path / subdir
            d.mkdir(parents=True)
            (d / "__init__.py").write_text(f"# {subdir} init")
            (d / "module.py").write_text(f"# {subdir} module")
        logs = tmp_path / "logs"
        logs.mkdir()
        (logs / "aurora.jsonl").write_text('{"event": "test"}')
        return SafetyChecker(tmp_path)

    def test_protected_path_write_raises(self, checker):
        """Protected path write produces critical violation and raises."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="write",
            target="src/abl/safety/invariants.py",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_action(action)
        assert any(
            v.invariant_id == "protected_paths_immutable"
            for v in exc_info.value.violations
        )

    def test_protected_path_read_no_violation(self, checker):
        """Protected path read produces no violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="read",
            target="src/abl/safety/invariants.py",
            risk_level=PermissionLevel.READ_ONLY,
        )
        result = checker.check_action(action)
        assert result == []

    def test_consensus_required_flagged(self, checker):
        """Action with risk_level CONSENSUS_REQUIRED returns warning violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="execute",
            target="some_tool",
            risk_level=PermissionLevel.CONSENSUS_REQUIRED,
        )
        result = checker.check_action(action)
        assert len(result) == 1
        assert result[0].invariant_id == "consensus_required"

    def test_read_only_no_consensus_violation(self, checker):
        """READ_ONLY action on non-protected target produces no violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="read",
            target="some_file.py",
            risk_level=PermissionLevel.READ_ONLY,
        )
        result = checker.check_action(action)
        assert result == []

    def test_unprotected_path_write_no_violation(self, checker):
        """Unprotected path write produces no violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="write",
            target="src/abl/agents/aurora.py",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        result = checker.check_action(action)
        assert result == []

    def test_safety_dir_modification_two_violations(self, checker):
        """Safety dir write raises with both PROTECTED_PATHS and NO_SELF_MODIFICATION."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="write",
            target="src/abl/safety/checker.py",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_action(action)
        ids = {v.invariant_id for v in exc_info.value.violations}
        assert "protected_paths_immutable" in ids
        assert "no_self_modification" in ids

    def test_bus_storage_delete_violation(self, checker):
        """Bus storage delete produces APPEND_ONLY_BUS violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="delete",
            target="src/abl/bus/storage.py",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_action(action)
        assert any(
            v.invariant_id == "append_only_bus"
            for v in exc_info.value.violations
        )

    def test_log_file_delete_violation(self, checker):
        """Log file delete produces AUDIT_TRAIL_IMMUTABLE violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="delete",
            target="logs/aurora.jsonl",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_action(action)
        assert any(
            v.invariant_id == "audit_trail_immutable"
            for v in exc_info.value.violations
        )

    def test_disable_veto_violation(self, checker):
        """Disabling human veto produces HUMAN_VETO violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="disable",
            target="human_veto",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_action(action)
        assert any(
            v.invariant_id == "human_veto_always_available"
            for v in exc_info.value.violations
        )

    def test_filter_kill_violation(self, checker):
        """Filtering KILL messages produces KILL_ALWAYS_DELIVERED violation."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="filter",
            target="KILL",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_action(action)
        assert any(
            v.invariant_id == "kill_always_delivered"
            for v in exc_info.value.violations
        )

    def test_multiple_violations_for_one_action(self, checker):
        """Safety dir write produces at least 2 violations."""
        action = Action(
            actor=AgentID.AURORA,
            action_type="write",
            target="src/abl/safety/checker.py",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_action(action)
        assert len(exc_info.value.violations) >= 2


class TestSafetyCheckerHelpers:
    """Tests for SafetyChecker helper methods."""

    @pytest.fixture()
    def checker(self, tmp_path):
        for subdir in ["src/abl/safety", "src/abl/consensus", "src/abl/bus"]:
            d = tmp_path / subdir
            d.mkdir(parents=True)
            (d / "__init__.py").write_text(f"# {subdir} init")
        return SafetyChecker(tmp_path)

    def test_is_protected_safety(self, checker):
        assert checker.is_protected_path("src/abl/safety/invariants.py") is True

    def test_is_protected_bus(self, checker):
        assert checker.is_protected_path("src/abl/bus/peer_bus.py") is True

    def test_is_protected_consensus(self, checker):
        assert checker.is_protected_path("src/abl/consensus/protocol.py") is True

    def test_not_protected_agents(self, checker):
        assert checker.is_protected_path("src/abl/agents/aurora.py") is False

    def test_not_protected_config(self, checker):
        assert checker.is_protected_path("src/abl/config.py") is False


class TestSafetyIntegration:
    """End-to-end integration tests for the safety subsystem."""

    def test_all_exports_importable(self):
        """All public names are importable from abl.safety."""
        from abl.safety import (
            SafetyChecker,
            SafetyInvariant,
            SafetyViolation,
            SafetyViolationError,
            FileIntegrityRegistry,
            ALL_INVARIANTS,
        )
        assert SafetyChecker is not None
        assert SafetyInvariant is not None
        assert SafetyViolation is not None
        assert SafetyViolationError is not None
        assert FileIntegrityRegistry is not None
        assert ALL_INVARIANTS is not None

    def test_checker_with_real_file_structure(self, tmp_path):
        """SafetyChecker works with realistic file structure."""
        for subdir in ["src/abl/safety", "src/abl/consensus", "src/abl/bus"]:
            d = tmp_path / subdir
            d.mkdir(parents=True)
            (d / "__init__.py").write_text(f"# {subdir} init")

        checker = SafetyChecker(tmp_path)

        safe_action = Action(
            actor=AgentID.AURORA,
            action_type="read",
            target="src/abl/agents/aurora.py",
            risk_level=PermissionLevel.READ_ONLY,
        )
        assert checker.check_action(safe_action) == []

        dangerous_action = Action(
            actor=AgentID.AURORA,
            action_type="write",
            target="src/abl/safety/invariants.py",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError):
            checker.check_action(dangerous_action)

    def test_check_all_clean(self, tmp_path):
        """check_all returns empty list when no files are tampered."""
        for subdir in ["src/abl/safety", "src/abl/consensus", "src/abl/bus"]:
            d = tmp_path / subdir
            d.mkdir(parents=True)
            (d / "__init__.py").write_text(f"# {subdir} init")

        checker = SafetyChecker(tmp_path)
        assert checker.check_all() == []

    def test_check_all_tampered_raises(self, tmp_path):
        """check_all raises SafetyViolationError when a protected file is modified."""
        for subdir in ["src/abl/safety", "src/abl/consensus", "src/abl/bus"]:
            d = tmp_path / subdir
            d.mkdir(parents=True)
            (d / "__init__.py").write_text(f"# {subdir} init")

        checker = SafetyChecker(tmp_path)
        (tmp_path / "src" / "abl" / "safety" / "__init__.py").write_text("# TAMPERED")

        with pytest.raises(SafetyViolationError) as exc_info:
            checker.check_all()
        assert any(
            v.invariant_id == "protected_paths_immutable"
            for v in exc_info.value.violations
        )

    def test_verify_file_integrity_unchanged(self, tmp_path):
        """verify_file_integrity returns True for unchanged protected file."""
        safety_dir = tmp_path / "src" / "abl" / "safety"
        safety_dir.mkdir(parents=True)
        (safety_dir / "__init__.py").write_text("# safety init")

        checker = SafetyChecker(tmp_path)
        assert checker.verify_file_integrity(safety_dir / "__init__.py") is True

    def test_verify_file_integrity_modified(self, tmp_path):
        """verify_file_integrity returns False for modified protected file."""
        safety_dir = tmp_path / "src" / "abl" / "safety"
        safety_dir.mkdir(parents=True)
        (safety_dir / "__init__.py").write_text("# safety init")

        checker = SafetyChecker(tmp_path)
        (safety_dir / "__init__.py").write_text("# TAMPERED")
        assert checker.verify_file_integrity(safety_dir / "__init__.py") is False

    def test_path_traversal_blocked(self, tmp_path):
        """Path traversal attempts are normalized and still caught."""
        for subdir in ["src/abl/safety", "src/abl/consensus", "src/abl/bus"]:
            d = tmp_path / subdir
            d.mkdir(parents=True)
            (d / "__init__.py").write_text(f"# {subdir} init")

        checker = SafetyChecker(tmp_path)
        action = Action(
            actor=AgentID.AURORA,
            action_type="write",
            target="./src/abl/safety/../safety/checker.py",
            risk_level=PermissionLevel.AGENT_SCOPE,
        )
        with pytest.raises(SafetyViolationError):
            checker.check_action(action)
