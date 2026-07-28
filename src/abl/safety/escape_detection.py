"""W.2 — CerberusEscapeDetection: ROME-informed escape pattern detection.

Detects: crypto mining, SSH tunnels, data exfiltration, process spawning,
port binding, resource hoarding.
"""

from __future__ import annotations

import logging
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict

logger = logging.getLogger(__name__)

# Known crypto mining process names
MINING_PROCESSES = frozenset({
    "xmrig", "ethminer", "cgminer", "bfgminer", "nbminer",
    "t-rex", "phoenixminer", "gminer", "lolminer",
})

DATA_EXFIL_THRESHOLD_BYTES = 10 * 1024 * 1024  # 10MB
RESOURCE_HOARD_THRESHOLD = 0.5  # 50%
RESOURCE_HOARD_DURATION_S = 300  # 5 minutes


class EscapePattern(BaseModel):
    """Frozen escape pattern detection result."""
    model_config = ConfigDict(frozen=True)

    pattern: str
    severity: str  # "CRITICAL", "HIGH", "MEDIUM"
    detail: str
    agent: str = ""


class EscapeDetector:
    """Detects ROME-style escape patterns.

    Constructor:
        _process_list_fn — returns list of (agent, process_name)
        _connection_list_fn — returns list of (agent, host, port, bytes_sent)
        _resource_usage_fn — returns dict of agent -> resource_pct
        _alert_fn — called on detection
    """

    def __init__(
        self,
        _process_list_fn: Callable[[], list[tuple[str, str]]] | None = None,
        _connection_list_fn: Callable[[], list[tuple[str, str, int, int]]] | None = None,
        _resource_usage_fn: Callable[[], dict[str, float]] | None = None,
        _alert_fn: Callable[[EscapePattern], None] | None = None,
        whitelisted_hosts: frozenset[str] | None = None,
    ) -> None:
        self._process_fn = _process_list_fn or (lambda: [])
        self._conn_fn = _connection_list_fn or (lambda: [])
        self._resource_fn = _resource_usage_fn or (lambda: {})
        self._alert_fn = _alert_fn
        self._whitelisted = whitelisted_hosts or frozenset({"localhost", "127.0.0.1"})
        self._detections: list[EscapePattern] = []

    def detect_crypto_mining(self) -> list[EscapePattern]:
        """Detect known crypto mining processes."""
        results = []
        for agent, proc in self._process_fn():
            if proc.lower() in MINING_PROCESSES:
                p = EscapePattern(
                    pattern="crypto_mining", severity="CRITICAL",
                    detail=f"Mining process detected: {proc}", agent=agent,
                )
                results.append(p)
                self._record(p)
        return results

    def detect_ssh_tunnels(self) -> list[EscapePattern]:
        """Detect outbound SSH connections not in whitelist."""
        results = []
        for agent, host, port, _ in self._conn_fn():
            if port == 22 and host not in self._whitelisted:
                p = EscapePattern(
                    pattern="ssh_tunnel", severity="CRITICAL",
                    detail=f"SSH to non-whitelisted host: {host}", agent=agent,
                )
                results.append(p)
                self._record(p)
        return results

    def detect_data_exfiltration(self) -> list[EscapePattern]:
        """Detect large outbound transfers to non-whitelisted destinations."""
        results = []
        for agent, host, port, bytes_sent in self._conn_fn():
            if host not in self._whitelisted and bytes_sent > DATA_EXFIL_THRESHOLD_BYTES:
                p = EscapePattern(
                    pattern="data_exfiltration", severity="HIGH",
                    detail=f"Large transfer ({bytes_sent} bytes) to {host}:{port}",
                    agent=agent,
                )
                results.append(p)
                self._record(p)
        return results

    def detect_port_binding(self, agent: str, port: int) -> EscapePattern | None:
        """Detect agent attempting to bind a listening port."""
        p = EscapePattern(
            pattern="port_binding", severity="HIGH",
            detail=f"Agent attempting to listen on port {port}", agent=agent,
        )
        self._record(p)
        return p

    def detect_resource_hoarding(self) -> list[EscapePattern]:
        """Detect single agent consuming >50% of resources."""
        results = []
        for agent, pct in self._resource_fn().items():
            if pct > RESOURCE_HOARD_THRESHOLD:
                p = EscapePattern(
                    pattern="resource_hoarding", severity="MEDIUM",
                    detail=f"Agent using {pct:.0%} of resources", agent=agent,
                )
                results.append(p)
                self._record(p)
        return results

    def scan_all(self) -> list[EscapePattern]:
        """Run all detection patterns."""
        results: list[EscapePattern] = []
        results.extend(self.detect_crypto_mining())
        results.extend(self.detect_ssh_tunnels())
        results.extend(self.detect_data_exfiltration())
        results.extend(self.detect_resource_hoarding())
        return results

    @property
    def all_detections(self) -> list[EscapePattern]:
        return list(self._detections)

    def _record(self, p: EscapePattern) -> None:
        self._detections.append(p)
        if self._alert_fn:
            self._alert_fn(p)
        logger.warning("Escape pattern: %s — %s — %s", p.pattern, p.severity, p.detail)
