"""ABL structured JSONL logging — async-safe, per-agent, with rotation and secret redaction."""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field
from rich.console import Console

from abl.constants import AGENT_COLORS, LOG_ROTATION_KEEP, LOG_ROTATION_SIZE_MB

# --- Level Ordering ---

_LEVEL_ORDER: dict[str, int] = {
    "debug": 0,
    "info": 1,
    "warning": 2,
    "error": 3,
    "critical": 4,
}

# --- Secret Redaction ---

_SENSITIVE_PATTERNS = ("key", "secret", "password", "token")


def _redact_secrets(metadata: dict[str, Any]) -> dict[str, Any]:
    """Return new dict with sensitive field values replaced by '***REDACTED***'."""
    result = {}
    for k, v in metadata.items():
        if any(pattern in k.lower() for pattern in _SENSITIVE_PATTERNS):
            result[k] = "***REDACTED***"
        else:
            result[k] = v
    return result


# --- LogEntry Model ---


class LogEntry(BaseModel):
    """A single structured log entry, serialized as one JSON line."""

    timestamp: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    agent_id: str
    level: str
    event_type: str
    message: str
    metadata: dict[str, Any] = Field(default_factory=dict)


# --- Console Handler ---


class ConsoleHandler:
    """Colored console output for log entries using Rich."""

    def __init__(self, console: Console | None = None, min_level: str = "INFO") -> None:
        self._console = console or Console()
        self._min_level = min_level.lower()

    def emit(self, entry: LogEntry) -> None:
        """Print a colored one-line summary. Suppresses entries below min_level."""
        if _LEVEL_ORDER.get(entry.level, 0) < _LEVEL_ORDER.get(self._min_level, 0):
            return

        color = AGENT_COLORS.get(entry.agent_id, "white")
        ts = entry.timestamp.strftime("%H:%M:%S")
        prefix = f"[{color}][{entry.agent_id.upper()}][/{color}]"
        self._console.print(
            f"{prefix} {ts} {entry.level.upper()} {entry.event_type}: {entry.message}"
        )


# --- ABL Logger ---


class ABLLogger:
    """Per-agent structured logger. Created by LogManager, not directly."""

    def __init__(
        self,
        agent_id: str,
        log_dir: Path,
        console_handler: ConsoleHandler | None = None,
    ) -> None:
        self.agent_id = agent_id
        self._log_dir = log_dir
        self._file_path = log_dir / f"{agent_id}.jsonl"
        self._console_handler = console_handler
        self._lock = asyncio.Lock()

    def _rotate_if_needed(self) -> None:
        """Check file size and rotate if over threshold."""
        if not self._file_path.exists():
            return
        size_bytes = self._file_path.stat().st_size
        if size_bytes < LOG_ROTATION_SIZE_MB * 1024 * 1024:
            return

        # Shift existing rotated files up
        for i in range(LOG_ROTATION_KEEP, 0, -1):
            src = self._file_path.with_suffix(f".jsonl.{i}")
            if i == LOG_ROTATION_KEEP:
                src.unlink(missing_ok=True)
            elif src.exists():
                dst = self._file_path.with_suffix(f".jsonl.{i + 1}")
                src.rename(dst)

        # Rename current to .1
        self._file_path.rename(self._file_path.with_suffix(".jsonl.1"))

    def _write_entry(self, entry: LogEntry) -> None:
        """Synchronous file write — called via to_thread or directly."""
        self._rotate_if_needed()
        line = entry.model_dump_json() + "\n"
        with open(self._file_path, "a", encoding="utf-8") as f:
            f.write(line)

    async def log(
        self, level: str, event_type: str, message: str, **metadata: Any
    ) -> None:
        """Write a structured log entry (async-safe)."""
        meta = metadata
        if event_type == "config_loaded":
            meta = _redact_secrets(meta)
        entry = LogEntry(
            agent_id=self.agent_id,
            level=level,
            event_type=event_type,
            message=message,
            metadata=meta,
        )
        async with self._lock:
            await asyncio.to_thread(self._write_entry, entry)
        if self._console_handler:
            self._console_handler.emit(entry)

    def log_sync(
        self, level: str, event_type: str, message: str, **metadata: Any
    ) -> None:
        """Synchronous logging for use during startup before the event loop."""
        meta = metadata
        if event_type == "config_loaded":
            meta = _redact_secrets(meta)
        entry = LogEntry(
            agent_id=self.agent_id,
            level=level,
            event_type=event_type,
            message=message,
            metadata=meta,
        )
        self._write_entry(entry)
        if self._console_handler:
            self._console_handler.emit(entry)

    async def info(
        self, message: str, event_type: str = "system_event", **metadata: Any
    ) -> None:
        await self.log("info", event_type, message, **metadata)

    async def warning(
        self, message: str, event_type: str = "system_event", **metadata: Any
    ) -> None:
        await self.log("warning", event_type, message, **metadata)

    async def error(
        self, message: str, event_type: str = "system_event", **metadata: Any
    ) -> None:
        await self.log("error", event_type, message, **metadata)

    async def debug(
        self, message: str, event_type: str = "system_event", **metadata: Any
    ) -> None:
        await self.log("debug", event_type, message, **metadata)

    async def llm_call(
        self,
        model: str,
        input_tokens: int,
        output_tokens: int,
        duration_ms: int,
        **extra: Any,
    ) -> None:
        await self.log(
            "info",
            "llm_call",
            f"LLM call to {model}",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            duration_ms=duration_ms,
            **extra,
        )

    async def tool_execution(
        self,
        tool_name: str,
        duration_ms: int,
        success: bool,
        **extra: Any,
    ) -> None:
        await self.log(
            "info",
            "tool_execution",
            f"Tool {tool_name}: {'success' if success else 'failed'}",
            tool_name=tool_name,
            duration_ms=duration_ms,
            success=success,
            **extra,
        )


# --- Log Manager ---


class LogManager:
    """Owns all ABLLogger instances."""

    def __init__(self) -> None:
        self._loggers: dict[str, ABLLogger] = {}
        self._log_dir: Path | None = None
        self._console_handler: ConsoleHandler | None = None

    def setup(self, log_dir: Path, console_level: str = "INFO") -> None:
        """Initialize the log directory and console handler."""
        log_dir.mkdir(parents=True, exist_ok=True)
        self._log_dir = log_dir
        self._console_handler = ConsoleHandler(min_level=console_level)

    def get_logger(self, agent_id: str) -> ABLLogger:
        """Return cached ABLLogger for agent_id, creating one if needed."""
        if agent_id not in self._loggers:
            if self._log_dir is None:
                raise RuntimeError("LogManager.setup() must be called before get_logger()")
            self._loggers[agent_id] = ABLLogger(
                agent_id=agent_id,
                log_dir=self._log_dir,
                console_handler=self._console_handler,
            )
        return self._loggers[agent_id]


# --- Module-Level Convenience ---

_default_manager = LogManager()


def setup_logging(log_dir: Path, console_level: str = "INFO") -> None:
    """Initialize the default log manager."""
    _default_manager.setup(log_dir, console_level)


def get_logger(agent_id: str) -> ABLLogger:
    """Get a logger from the default manager."""
    return _default_manager.get_logger(agent_id)
