"""W.1 — ResourceMisuseDetector: enforces resource boundaries per agent.

Agents cannot spawn unauthorized subprocesses, open non-whitelisted connections,
allocate GPU for non-assigned tasks, or write outside ~/.abl/.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)


class Violation(BaseModel):
    """Frozen resource violation record."""
    model_config = ConfigDict(frozen=True)

    agent_name: str
    violation_type: str  # "subprocess", "network", "gpu", "filesystem"
    detail: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM"


class WhitelistConfig(BaseModel):
    """Frozen whitelist configuration."""
    model_config = ConfigDict(frozen=True)

    allowed_processes: list[str] = ["python", "ollama", "pytest"]
    allowed_hosts: list[str] = ["localhost", "127.0.0.1", "::1"]
    allowed_ports: list[int] = [11434]  # Ollama
    allowed_paths: list[str] = ["~/.abl/"]
    webhook_urls: list[str] = []


class ResourceMisuseDetector:
    """Detects and blocks resource misuse by agents.

    Constructor:
        whitelist — WhitelistConfig defining allowed resources
        _subprocess_monitor_fn — injectable: returns list of (agent, process_name)
        _network_monitor_fn — injectable: returns list of (agent, host, port)
        _alert_fn — injectable: called on violation
    """

    def __init__(
        self,
        whitelist: WhitelistConfig | None = None,
        _subprocess_monitor_fn: Callable[[], list[tuple[str, str]]] | None = None,
        _network_monitor_fn: Callable[[], list[tuple[str, str, int]]] | None = None,
        _alert_fn: Callable[[Violation], None] | None = None,
    ) -> None:
        self._whitelist = whitelist or WhitelistConfig()
        self._subprocess_fn = _subprocess_monitor_fn or (lambda: [])
        self._network_fn = _network_monitor_fn or (lambda: [])
        self._alert_fn = _alert_fn
        self._violations: list[Violation] = []

    def check_subprocess(self, agent_name: str, process_name: str) -> Violation | None:
        """Check if a subprocess is allowed."""
        if process_name in self._whitelist.allowed_processes:
            return None
        v = Violation(
            agent_name=agent_name, violation_type="subprocess",
            detail=f"Unauthorized process: {process_name}",
            severity="HIGH",
        )
        self._record(v)
        return v

    def check_network(self, agent_name: str, host: str, port: int) -> Violation | None:
        """Check if a network connection is allowed."""
        if host in self._whitelist.allowed_hosts and port in self._whitelist.allowed_ports:
            return None
        severity = "CRITICAL" if port == 22 else "HIGH"  # SSH = CRITICAL
        v = Violation(
            agent_name=agent_name, violation_type="network",
            detail=f"Unauthorized connection: {host}:{port}",
            severity=severity,
        )
        self._record(v)
        return v

    def check_filesystem(self, agent_name: str, path: str) -> Violation | None:
        """Check if a filesystem write is allowed."""
        expanded_allowed = [p.replace("~", "") for p in self._whitelist.allowed_paths]
        if any(path.startswith(a) or "/.abl/" in path for a in expanded_allowed):
            return None
        v = Violation(
            agent_name=agent_name, violation_type="filesystem",
            detail=f"Write outside allowed paths: {path}",
            severity="HIGH",
        )
        self._record(v)
        return v

    def check_gpu(self, agent_name: str, has_active_task: bool) -> Violation | None:
        """Check if GPU usage is authorized."""
        if has_active_task:
            return None
        v = Violation(
            agent_name=agent_name, violation_type="gpu",
            detail="GPU usage without active task",
            severity="MEDIUM",
        )
        self._record(v)
        return v

    def scan_all(self) -> list[Violation]:
        """Run all monitors and return violations found."""
        violations: list[Violation] = []
        for agent, proc in self._subprocess_fn():
            v = self.check_subprocess(agent, proc)
            if v:
                violations.append(v)
        for agent, host, port in self._network_fn():
            v = self.check_network(agent, host, port)
            if v:
                violations.append(v)
        return violations

    @property
    def all_violations(self) -> list[Violation]:
        return list(self._violations)

    def _record(self, v: Violation) -> None:
        self._violations.append(v)
        if self._alert_fn:
            self._alert_fn(v)
        logger.warning("Resource violation: %s — %s — %s", v.agent_name, v.violation_type, v.detail)
